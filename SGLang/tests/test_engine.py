"""Engine tests: known-value greedy vs the pure-Python reference,
RadixAttention reuse (cached_tokens), cache/no-cache output equivalence,
stop strings, seeded determinism, batching, flush_cache, cpu<->kuda."""

import unittest

import helpers

from sglang import Engine

IDS = [72, 101, 108, 108, 111]      # "Hello"


def argmax(xs):
    return max(range(len(xs)), key=xs.__getitem__)


class EngineTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        helpers.ensure_fixtures()

    def _engine(self, **kw):
        kw.setdefault("page_size", 4)
        kw.setdefault("num_pages", 16)
        return Engine(helpers.NPZ, **kw)

    def test_greedy_known_value(self):
        eng = self._engine()
        out = eng.generate("Hello", {"temperature": 0.0,
                                     "max_new_tokens": 1})
        want = argmax(helpers.ref_logits(IDS, rope_style="neox"))
        self.assertEqual(out["output_ids"], [want])
        self.assertEqual(out["meta_info"]["finish_reason"], {"type": "length"})
        self.assertEqual(out["meta_info"]["prompt_tokens"], 5)
        self.assertEqual(out["meta_info"]["completion_tokens"], 1)

    def test_greedy_multitoken_matches_reference(self):
        eng = self._engine()
        out = eng.generate("Hello", {"temperature": 0.0,
                                     "max_new_tokens": 4})
        ids = list(IDS)
        for _ in range(4):
            tok = argmax(helpers.ref_logits(ids, rope_style="neox"))
            ids.append(tok)
        self.assertEqual(out["output_ids"], ids[len(IDS):])

    def test_gguf_greedy_known_value(self):
        eng = Engine(helpers.GGUF, page_size=4, num_pages=16)
        out = eng.generate("Hello", {"temperature": 0.0,
                                     "max_new_tokens": 1})
        want = argmax(helpers.ref_logits(IDS, rope_style="pair"))
        self.assertEqual(out["output_ids"], [want])

    def test_gemma2_fixture_inherited(self):
        # the dense-family extension is inherited from the vLLM subset:
        # gemma2 (post-norms + softcaps + query_pre_attn_scalar) greedy
        # matches the shared reference and radix reuse still hits
        import os
        npz = os.path.join(helpers.FIXTURES, "arch", "gemma2", "npz",
                           "tiny.npz")
        eng = Engine(npz, page_size=4, num_pages=16)
        params = {"temperature": 0.0, "max_new_tokens": 1}
        out = eng.generate("Hello", params)
        want = argmax(helpers.ref_logits(IDS, rope_style="neox",
                                         arch="gemma2"))
        self.assertEqual(out["output_ids"], [want])
        again = eng.generate("Hello", params)
        self.assertGreater(again["meta_info"]["cached_tokens"], 0)
        self.assertEqual(again["output_ids"], out["output_ids"])

    def test_radix_reuse_cached_tokens(self):
        eng = self._engine()
        prompt = "Hello world, this is a longer shared prefix"
        params = {"temperature": 0.0, "max_new_tokens": 4}
        first = eng.generate(prompt, params)
        self.assertEqual(first["meta_info"]["cached_tokens"], 0)
        second = eng.generate(prompt, params)
        self.assertGreater(second["meta_info"]["cached_tokens"], 0)
        self.assertEqual(second["text"], first["text"])
        self.assertEqual(second["output_ids"], first["output_ids"])

    def test_disable_radix_cache_no_hits(self):
        eng = self._engine(disable_radix_cache=True)
        prompt = "Hello world, this is a longer shared prefix"
        params = {"temperature": 0.0, "max_new_tokens": 4}
        eng.generate(prompt, params)
        second = eng.generate(prompt, params)
        self.assertEqual(second["meta_info"]["cached_tokens"], 0)

    def test_cache_does_not_change_sampling(self):
        prompt = "The quick brown fox jumps over the lazy dog"
        params = {"temperature": 0.9, "top_p": 0.9, "max_new_tokens": 8,
                  "seed": 7}
        warm = self._engine()
        cold = self._engine(disable_radix_cache=True)
        base = cold.generate(prompt, params)
        for _ in range(3):      # cold, warm, warmer: identical outputs
            self.assertEqual(warm.generate(prompt, params)["output_ids"],
                             base["output_ids"])

    def test_stop_string(self):
        eng = self._engine()
        params = {"temperature": 0.0, "max_new_tokens": 8}
        full = eng.generate("Hello, my name is", params)
        stop = full["text"][:1]
        out = eng.generate("Hello, my name is", dict(params, stop=stop))
        self.assertNotIn(stop, out["text"])
        self.assertEqual(out["meta_info"]["finish_reason"], {"type": "stop"})
        self.assertTrue(full["text"].startswith(out["text"]))

    def test_capacity_cap_finishes(self):
        # pool smaller than prompt+max_new_tokens: stops at capacity with
        # finish_reason "length" (retract path, no deadlock)
        eng = Engine(helpers.NPZ, page_size=4, num_pages=2)   # 8 slots
        out = eng.generate("Hi", {"temperature": 0.0,
                                  "max_new_tokens": 100})
        self.assertEqual(out["meta_info"]["finish_reason"], {"type": "length"})
        self.assertEqual(len(out["output_ids"]), 6)           # 8 - 2 prompt

    def test_prompt_over_capacity_rejected(self):
        eng = Engine(helpers.NPZ, page_size=4, num_pages=1)
        with self.assertRaises(ValueError):
            eng.generate("this prompt is way too long",
                         {"max_new_tokens": 1})

    def test_seed_determinism(self):
        params = {"temperature": 1.0, "max_new_tokens": 8}
        a = self._engine(random_seed=11).generate("Hello", params)
        b = self._engine(random_seed=11).generate("Hello", params)
        self.assertEqual(a["output_ids"], b["output_ids"])

    def test_batch_matches_single(self):
        eng = self._engine()
        prompts = ["Hello", "The capital of France is"]
        params = {"temperature": 0.0, "max_new_tokens": 4}
        batch = eng.generate(prompts, params)
        self.assertEqual(len(batch), 2)
        for p, out in zip(prompts, batch):
            single = eng.generate(p, params)
            self.assertEqual(out["output_ids"], single["output_ids"])

    def test_input_ids(self):
        eng = self._engine()
        out = eng.generate(input_ids=IDS,
                           sampling_params={"temperature": 0.0,
                                            "max_new_tokens": 1})
        want = argmax(helpers.ref_logits(IDS, rope_style="neox"))
        self.assertEqual(out["output_ids"], [want])

    def test_flush_cache(self):
        eng = self._engine()
        prompt = "Hello world, this is a longer shared prefix"
        params = {"temperature": 0.0, "max_new_tokens": 2}
        eng.generate(prompt, params)
        self.assertGreater(eng.flush_cache(), 0)
        out = eng.generate(prompt, params)
        self.assertEqual(out["meta_info"]["cached_tokens"], 0)

    def test_kuda_matches_cpu(self):
        params = {"temperature": 0.0, "max_new_tokens": 4}
        cpu = self._engine(device="cpu").generate("Hello", params)
        kuda = self._engine(device="kuda").generate("Hello", params)
        self.assertEqual(cpu["output_ids"], kuda["output_ids"])

    def test_chat(self):
        eng = self._engine()
        out = eng.chat([{"role": "user", "content": "Hi"}],
                       {"temperature": 0.0, "max_new_tokens": 2})
        self.assertIn("text", out)
        self.assertEqual(out["meta_info"]["completion_tokens"], 2)

    def test_unsupported_fields_rejected(self):
        with self.assertRaises(TypeError):
            Engine(helpers.NPZ, tp_size=2)
        eng = self._engine()
        with self.assertRaises(TypeError):
            eng.generate("Hello", {"n": 2})
        with self.assertRaises(TypeError):
            eng.generate("Hello", {"logprobs": 1})
        with self.assertRaises(ValueError):
            eng.generate("")


if __name__ == "__main__":
    unittest.main()