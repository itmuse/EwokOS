"""Cache-aware continuous-batching scheduler (SGLang-style).

Every schedule() builds ONE step: continue chunked prefills in flight,
admit waiting requests in policy order, then one decode token per
fully-prefilled running request.  Policies:
- "lpm" (default): longest cached-prefix match first — requests that
  reuse more RadixAttention pages jump the queue, ties keep FCFS order;
  a waiting request that does not fit is skipped (a later, smaller one
  may still fit).
- "fcfs": arrival order; a head that does not fit blocks the queue.

Preemption is SGLang's retract: when a decode cannot reserve its next
page, the failing request is retracted to the waiting queue — its
computed full pages STAY in the radix tree (unlocked, evictable), so the
re-prefill normally hits its own cached prefix instead of recomputing
from zero.  The engine caps sequences at the cache capacity, so a
retracted request's prefill target always fits an empty pool.
"""

from vllm.engine.scheduler import ScheduledEntry
from vllm.engine.sequence import WAITING, RUNNING, FINISHED


class Scheduler:

    def __init__(self, radix_cache, sched_cfg, policy="lpm"):
        if policy not in ("lpm", "fcfs"):
            raise ValueError("schedule_policy must be 'lpm' or 'fcfs'")
        self.cache = radix_cache
        self.cfg = sched_cfg
        self.policy = policy
        self.waiting = []           # arrival order (seq_id breaks ties)
        self.running = []

    def add_sequence(self, seq):
        self.waiting.append(seq)

    def has_unfinished(self):
        return bool(self.waiting or self.running)

    def _prefill_entry(self, seq, chunk):
        start = seq.num_computed_tokens
        ps = self.cache.page_size
        tokens = seq.tokens[start:start + chunk]
        slots = [(seq.block_table[(start + i) // ps], (start + i) % ps)
                 for i in range(chunk)]
        return ScheduledEntry(seq, tokens, list(range(start, start + chunk)),
                              slots, True)

    def _admit(self, seq):
        """Reserve the whole prefill target; False when it does not fit."""
        ps = self.cache.page_size
        target = seq.prompt_len
        hit = self.cache.match_prefix(seq, seq.tokens[:target])
        need = (target + ps - 1) // ps - len(seq.block_table)
        if not self.cache.can_allocate(need):
            self.cache.unmatch(seq)     # undo the match locks, keep the tree
            return False
        # the last prompt token must always be computed: its logits
        # produce the first sample (a full hit re-writes the last slot
        # with identical K/V, which is safe)
        seq.num_computed_tokens = min(hit, target - 1)
        seq.cached_tokens += seq.num_computed_tokens
        for _ in range(need):
            bid = self.cache.alloc_page()
            if bid is None:
                raise RuntimeError("admission: page pool exhausted")
            seq.block_table.append(bid)
        return True

    def _retract(self, seq):
        """Retract to waiting; computed full pages stay cached."""
        self.running.remove(seq)
        self.cache.cache_unfinished_req(seq)
        self.cache.release(seq)
        seq.prefill_len = len(seq.tokens)
        seq.num_computed_tokens = 0
        seq.status = WAITING
        self.waiting.insert(0, seq)

    def _waiting_order(self):
        if self.policy == "fcfs":
            return list(self.waiting)
        # longest prefix match first, arrival (seq_id) breaks ties
        return sorted(self.waiting,
                      key=lambda s: (-self.cache.peek(s.tokens[:s.prompt_len]),
                                     s.seq_id))

    def schedule(self):
        budget = self.cfg.max_num_batched_tokens
        entries = []

        # 1. continue chunked prefills already in flight
        for seq in self.running:
            if budget <= 0:
                break
            if seq.num_computed_tokens < seq.prompt_len:
                chunk = min(seq.prompt_len - seq.num_computed_tokens, budget)
                entries.append(self._prefill_entry(seq, chunk))
                budget -= chunk

        # 2. admit waiting requests in policy order
        for seq in self._waiting_order():
            if budget <= 0:
                break
            if len(self.running) >= self.cfg.max_num_seqs:
                break
            if seq.num_computed_tokens == 0 and not seq.block_table:
                if not self._admit(seq):
                    if self.policy == "fcfs":
                        break       # keep queue order
                    continue        # lpm: a smaller request may still fit
            self.waiting.remove(seq)
            seq.status = RUNNING
            self.running.append(seq)
            remaining = seq.prompt_len - seq.num_computed_tokens
            if remaining == 0:
                continue            # fully cached: decode picks it up below
            chunk = min(remaining, budget)
            entries.append(self._prefill_entry(seq, chunk))
            budget -= chunk

        # 3. decodes: one token per fully-prefilled running request
        ps = self.cache.page_size
        for seq in list(self.running):
            if seq.num_computed_tokens < seq.prompt_len:
                continue            # prefill still chunking
            if seq.num_computed_tokens % ps == 0 and \
                    not self.cache.can_allocate(1):
                self._retract(seq)
                continue
            pos = seq.num_computed_tokens
            if pos % ps == 0:
                bid = self.cache.alloc_page()
                if bid is None:
                    raise RuntimeError("decode: page pool exhausted")
                seq.block_table.append(bid)
            else:
                bid = seq.block_table[-1]
            entries.append(ScheduledEntry(seq, [seq.tokens[pos]], [pos],
                                          [(bid, pos % ps)], False))
        return entries

    def finish(self, seq, reason):
        seq.status = FINISHED
        seq.finish_reason = reason
        if seq in self.running:
            self.running.remove(seq)
        if seq in self.waiting:
            self.waiting.remove(seq)
        self.cache.cache_finished_req(seq)