"""RadixCache tests: page-aligned matching, lock refs, dedup, LRU
eviction, cascading leaf removal, flush and the disabled mode."""

import unittest

from vllm.sampling_params import SamplingParams
from vllm.engine.sequence import Sequence

from sglang.srt.mem_cache.radix_cache import RadixCache


def new_req(tokens):
    seq = Sequence(0, "r", tokens, SamplingParams())
    seq.locked_nodes = []
    seq.cached_tokens = 0
    return seq


def fill(cache, tokens):
    """Simulate a request that computed every token of `tokens`."""
    req = new_req(tokens)
    ps = cache.page_size
    for _ in range((len(tokens) + ps - 1) // ps):
        bid = cache.alloc_page()
        assert bid is not None
        req.block_table.append(bid)
    req.num_computed_tokens = len(tokens)
    cache.cache_unfinished_req(req)
    return req


class TestRadixCache(unittest.TestCase):

    def test_alloc_free_pool(self):
        c = RadixCache(4, 4)
        self.assertEqual(c.num_free(), 4)
        pages = [c.alloc_page() for _ in range(4)]
        self.assertEqual(len(set(pages)), 4)
        self.assertIsNone(c.alloc_page())
        for p in pages:
            c.free_page(p)
        self.assertEqual(c.num_free(), 4)

    def test_insert_match_roundtrip(self):
        c = RadixCache(4, 4)
        tokens = [1, 2, 3, 4, 5, 6, 7, 8]
        req = fill(c, tokens)
        pages = list(req.block_table)
        c.cache_finished_req(req)
        other = new_req(tokens)
        hit = c.match_prefix(other, tokens)
        self.assertEqual(hit, 8)
        self.assertEqual(other.block_table, pages)
        c.unmatch(other)

    def test_partial_page_not_cached(self):
        c = RadixCache(4, 4)
        req = fill(c, [1, 2, 3, 4, 5, 6])    # 1 full page + 2-token tail
        c.cache_finished_req(req)
        self.assertEqual(c.peek([1, 2, 3, 4, 5, 6]), 4)
        # the partial tail page went back to the pool
        self.assertEqual(c.num_free(), 3)

    def test_match_locks_against_eviction(self):
        c = RadixCache(2, 4)
        req = fill(c, [1, 2, 3, 4])
        c.cache_finished_req(req)
        holder = new_req([1, 2, 3, 4])
        self.assertEqual(c.match_prefix(holder, [1, 2, 3, 4]), 4)
        self.assertEqual(c.evict(2), 0)     # locked: nothing evictable
        c.unmatch(holder)
        self.assertEqual(c.evict(2), 1)
        self.assertEqual(c.peek([1, 2, 3, 4]), 0)

    def test_lru_eviction_order(self):
        c = RadixCache(2, 4)
        a = fill(c, [1, 2, 3, 4])
        c.cache_finished_req(a)
        b = fill(c, [5, 6, 7, 8])
        c.cache_finished_req(b)
        touch = new_req([1, 2, 3, 4])
        c.match_prefix(touch, [1, 2, 3, 4])   # refresh A's access time
        c.unmatch(touch)
        self.assertEqual(c.evict(1), 1)
        self.assertEqual(c.peek([5, 6, 7, 8]), 0)   # B was LRU
        self.assertEqual(c.peek([1, 2, 3, 4]), 4)

    def test_insert_dedups_duplicate_pages(self):
        c = RadixCache(4, 4)
        tokens = [1, 2, 3, 4]
        first = fill(c, tokens)
        tree_page = first.block_table[0]
        c.cache_finished_req(first)
        free_before = c.num_free()
        dup = fill(c, tokens)               # private page, same content
        self.assertEqual(dup.block_table, [tree_page])
        # the duplicate private page went straight back to the pool
        self.assertEqual(c.num_free(), free_before)
        c.cache_finished_req(dup)
        self.assertEqual(c.num_free(), free_before)

    def test_eviction_cascades_to_parent(self):
        c = RadixCache(2, 4)
        req = fill(c, [1, 2, 3, 4, 5, 6, 7, 8])   # chain of two pages
        c.cache_finished_req(req)
        self.assertEqual(c.num_evictable(), 2)
        self.assertEqual(c.evict(2), 2)           # leaf first, then parent
        self.assertEqual(c.peek([1, 2, 3, 4]), 0)
        self.assertEqual(c.num_free(), 2)

    def test_locked_ancestor_blocks_evictable_count(self):
        c = RadixCache(2, 4)
        req = fill(c, [1, 2, 3, 4, 5, 6, 7, 8])
        c.cache_finished_req(req)
        holder = new_req([1, 2, 3, 4])
        c.match_prefix(holder, [1, 2, 3, 4])      # locks the first page only
        # leaf page 2 is evictable; page 1 is locked
        self.assertEqual(c.num_evictable(), 1)
        self.assertEqual(c.evict(2), 1)
        self.assertEqual(c.peek([1, 2, 3, 4]), 4)
        c.unmatch(holder)

    def test_flush_keeps_locked_pages(self):
        c = RadixCache(2, 4)
        a = fill(c, [1, 2, 3, 4])
        c.cache_finished_req(a)
        b = fill(c, [5, 6, 7, 8])
        c.cache_finished_req(b)
        holder = new_req([1, 2, 3, 4])
        c.match_prefix(holder, [1, 2, 3, 4])
        self.assertEqual(c.flush(), 1)
        self.assertEqual(c.peek([1, 2, 3, 4]), 4)
        self.assertEqual(c.peek([5, 6, 7, 8]), 0)
        c.unmatch(holder)

    def test_can_allocate_counts_evictable(self):
        c = RadixCache(2, 4)
        req = fill(c, [1, 2, 3, 4, 5, 6, 7, 8])
        c.cache_finished_req(req)
        self.assertEqual(c.num_free(), 0)
        self.assertTrue(c.can_allocate(2))
        self.assertFalse(c.can_allocate(3))
        self.assertIsNotNone(c.alloc_page())      # evicts on demand

    def test_disable_mode(self):
        c = RadixCache(2, 4, disable=True)
        req = fill(c, [1, 2, 3, 4])
        c.cache_finished_req(req)
        self.assertEqual(c.peek([1, 2, 3, 4]), 0)
        self.assertEqual(c.num_evictable(), 0)
        self.assertEqual(c.num_free(), 2)         # everything freed
        other = new_req([1, 2, 3, 4])
        self.assertEqual(c.match_prefix(other, [1, 2, 3, 4]), 0)
        self.assertEqual(other.block_table, [])


if __name__ == "__main__":
    unittest.main()