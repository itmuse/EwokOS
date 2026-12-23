"""Scheduler tests: LPM vs FCFS admission, chunked prefill, running cap,
decode page boundaries, retract preemption and cache-hit re-admission.

No model: schedule() is pure bookkeeping, so the engine's post-step
side effects (num_computed_tokens += chunk, cache_unfinished_req) are
emulated by hand between schedule() calls.
"""

import unittest

from vllm.config import SchedulerConfig
from vllm.sampling_params import SamplingParams
from vllm.engine.sequence import Sequence, WAITING, RUNNING

from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.managers.scheduler import Scheduler


def make_seq(seq_id, tokens, max_tokens=16):
    seq = Sequence(seq_id, "r%d" % seq_id, tokens,
                   SamplingParams(max_tokens=max_tokens))
    seq.locked_nodes = []
    seq.cached_tokens = 0
    return seq


def apply_entries(cache, entries):
    """Emulate the engine's post-execute bookkeeping (no sampling)."""
    for e in entries:
        e.seq.num_computed_tokens += len(e.token_ids)
        cache.cache_unfinished_req(e.seq)


def seed_cache(cache, tokens):
    """Run a fake finished request so tokens' full pages sit in the tree."""
    seq = make_seq(999, tokens)
    ps = cache.page_size
    seq.num_computed_tokens = len(tokens)
    for _ in range((len(tokens) + ps - 1) // ps):
        seq.block_table.append(cache.alloc_page())
    cache.cache_finished_req(seq)


class TestScheduler(unittest.TestCase):

    def _setup(self, num_pages=8, ps=4, policy="lpm", budget=512, cap=8):
        cache = RadixCache(num_pages, ps)
        sched = Scheduler(cache, SchedulerConfig(
            max_num_seqs=cap, max_num_batched_tokens=budget), policy=policy)
        return cache, sched

    def test_fcfs_admission_order(self):
        cache, sched = self._setup(policy="fcfs")
        a, b = make_seq(1, [1] * 4), make_seq(2, [2] * 4)
        sched.add_sequence(a)
        sched.add_sequence(b)
        entries = sched.schedule()
        self.assertEqual([e.seq for e in entries], [a, b])

    def test_lpm_jumps_queue(self):
        cache, sched = self._setup(policy="lpm")
        seed_cache(cache, [9] * 8)
        a = make_seq(1, [1] * 4)            # no cached prefix
        b = make_seq(2, [9] * 8 + [2] * 4)  # 8-token cached prefix
        sched.add_sequence(a)
        sched.add_sequence(b)
        entries = sched.schedule()
        self.assertIs(entries[0].seq, b)
        self.assertEqual(b.cached_tokens, 8)  # full 8-token prefix hit
        apply_entries(cache, entries)
        self.assertEqual(b.num_computed_tokens, 12)

    def test_lpm_tie_keeps_fcfs(self):
        cache, sched = self._setup(policy="lpm")
        a, b = make_seq(1, [1] * 4), make_seq(2, [2] * 4)
        sched.add_sequence(a)
        sched.add_sequence(b)
        entries = sched.schedule()
        self.assertEqual([e.seq for e in entries], [a, b])

    def test_chunked_prefill_budget(self):
        cache, sched = self._setup(budget=4)
        a = make_seq(1, list(range(10)))
        sched.add_sequence(a)
        entries = sched.schedule()
        self.assertEqual(len(entries), 1)
        self.assertEqual(len(entries[0].token_ids), 4)
        self.assertTrue(entries[0].is_prefill)
        apply_entries(cache, entries)
        entries = sched.schedule()
        self.assertEqual(len(entries[0].token_ids), 4)
        apply_entries(cache, entries)
        entries = sched.schedule()
        self.assertEqual(len(entries[0].token_ids), 2)
        apply_entries(cache, entries)
        # fully prefilled: next step is a decode of the sampled token
        a.tokens.append(42)
        entries = sched.schedule()
        self.assertFalse(entries[0].is_prefill)
        self.assertEqual(entries[0].token_ids, [42])
        self.assertEqual(entries[0].positions, [10])

    def test_max_running_cap(self):
        cache, sched = self._setup(cap=1)
        a, b = make_seq(1, [1] * 4), make_seq(2, [2] * 4)
        sched.add_sequence(a)
        sched.add_sequence(b)
        entries = sched.schedule()
        self.assertEqual([e.seq for e in entries], [a])
        self.assertIn(b, sched.waiting)
        sched.finish(a, "length")
        entries = sched.schedule()
        self.assertEqual([e.seq for e in entries], [b])

    def test_decode_page_boundary_allocates(self):
        cache, sched = self._setup()
        a = make_seq(1, [1] * 4)            # exactly one full page
        sched.add_sequence(a)
        apply_entries(cache, sched.schedule())
        a.tokens.append(42)
        entries = sched.schedule()
        self.assertEqual(len(a.block_table), 2)   # new page at pos 4
        self.assertEqual(entries[0].slots,
                         [(a.block_table[1], 0)])

    def test_retract_preserves_cached_prefix(self):
        # capacity 8: A fills both pages, B waits; A's decode cannot
        # append -> A retracts, its full pages stay in the tree.
        cache, sched = self._setup(num_pages=2)
        a = make_seq(1, list(range(8)))
        b = make_seq(2, [5] * 4)
        sched.add_sequence(a)
        sched.add_sequence(b)
        apply_entries(cache, sched.schedule())
        self.assertIn(b, sched.waiting)     # no page for B yet
        a.tokens.append(42)
        entries = sched.schedule()
        self.assertIn(a, sched.waiting)     # retracted
        self.assertEqual(a.status, WAITING)
        self.assertEqual(a.num_computed_tokens, 0)
        self.assertEqual(a.prefill_len, 9)  # prompt + sampled token
        self.assertEqual(cache.peek(a.tokens[:8]), 8)   # prefix preserved
        # admission runs before decode preemption, so B joins next step
        self.assertEqual(entries, [])
        entries = sched.schedule()
        self.assertEqual([e.seq for e in entries], [b])  # B admitted via evict

    def test_readmission_hits_own_retracted_prefix(self):
        # A's prompt fills page 1 exactly; B holds a partial page 2.
        # A's decode crosses the page boundary with a full pool -> retract.
        cache, sched = self._setup(num_pages=2)
        a = make_seq(1, [1] * 4)
        b = make_seq(2, [5] * 3)
        sched.add_sequence(a)
        sched.add_sequence(b)
        apply_entries(cache, sched.schedule())
        a.tokens.append(42)
        b.tokens.append(43)
        entries = sched.schedule()          # A retracts, B decodes in-page
        self.assertIn(a, sched.waiting)
        self.assertEqual([e.seq for e in entries], [b])
        apply_entries(cache, entries)
        sched.finish(b, "length")           # B leaves, its page stays cached
        entries = sched.schedule()          # re-admit A: own prefix hits
        self.assertIs(entries[0].seq, a)
        self.assertEqual(a.status, RUNNING)
        self.assertEqual(a.cached_tokens, 4)    # whole prompt page hit
        self.assertEqual(a.num_computed_tokens, 4)
        # only the appended token needs prefill now
        self.assertEqual(entries[0].token_ids, [42])
        self.assertTrue(entries[0].is_prefill)

    def test_finish_caches_output_pages(self):
        cache, sched = self._setup()
        a = make_seq(1, [1] * 4)
        sched.add_sequence(a)
        apply_entries(cache, sched.schedule())
        for t in range(4):                  # decode 4 more tokens
            a.tokens.append(10 + t)
            apply_entries(cache, sched.schedule())
        self.assertEqual(a.num_computed_tokens, 8)
        sched.finish(a, "length")
        self.assertEqual(cache.peek(a.tokens), 8)   # prompt+output cached
        self.assertEqual(cache.num_free(), 6)       # 2 pages stay in tree

    def test_fcfs_head_blocks_queue(self):
        cache, sched = self._setup(num_pages=1, policy="fcfs")
        a = make_seq(1, [1] * 8)            # needs 2 pages: never fits
        b = make_seq(2, [2] * 4)
        sched.add_sequence(a)
        sched.add_sequence(b)
        self.assertEqual(sched.schedule(), [])
        self.assertEqual(sched.waiting, [a, b])

    def test_lpm_skips_unfittable_head(self):
        cache, sched = self._setup(num_pages=1, policy="lpm")
        a = make_seq(1, [1] * 8)            # needs 2 pages: skipped
        b = make_seq(2, [2] * 4)
        sched.add_sequence(a)
        sched.add_sequence(b)
        entries = sched.schedule()
        self.assertEqual([e.seq for e in entries], [b])
        self.assertEqual(sched.waiting, [a])


if __name__ == "__main__":
    unittest.main()