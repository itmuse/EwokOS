"""Arch-variant tests: gemma / gemma2 / phi3 fixtures load with the right
traits, weights are identical across npz/HF/GGUF (norm fold + fused split),
logits match the pure-Python reference on cpu and kuda, generation works,
and the GGUF chat templates render the gemma / phi3 styles."""

import math
import os
import unittest

import helpers

from vllm import LLM, SamplingParams
from vllm.engine.block_manager import BlockManager
from vllm.engine.scheduler import ScheduledEntry
from vllm.engine.sequence import Sequence
from vllm.model_executor.llama import LlamaModel
from vllm.model_executor.loader import load_model
from vllm.tokenizer import get_tokenizer

IDS = [72, 101, 108, 108, 111]      # "Hello"
ARCHES = ("gemma", "gemma2", "phi3")


def arch_paths(arch):
    d = os.path.join(helpers.FIXTURES, "arch", arch)
    return (os.path.join(d, "npz", "tiny.npz"),
            os.path.join(d, "hf"),
            os.path.join(d, "gguf", "tiny.gguf"))


def prefill_entry(model, ids, num_blocks=8, block_size=16):
    """One full-prefill step wired by hand (same as test_engine)."""
    model.init_kv(num_blocks, block_size)
    bm = BlockManager(num_blocks, block_size, copy_block=model.copy_block)
    seq = Sequence(1, "r", ids, SamplingParams())
    bm.allocate_prompt(seq, len(ids))
    slots = [(seq.block_table[i // block_size], i % block_size)
             for i in range(len(ids))]
    entry = ScheduledEntry(seq, list(ids), list(range(len(ids))), slots,
                           True)
    return bm, seq, entry


class TestArchTraits(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        helpers.ensure_fixtures()

    def test_traits_all_formats(self):
        for arch in ARCHES:
            gemma = arch in ("gemma", "gemma2")
            for path in arch_paths(arch):
                cfg, _ = load_model(path)
                self.assertEqual(cfg.arch, arch, path)
                self.assertEqual(cfg.rope_style, "neox", path)
                self.assertEqual(cfg.mlp_act, "gelu" if gemma else "silu",
                                 path)
                self.assertEqual(cfg.embd_scale,
                                 math.sqrt(64) if gemma else 1.0, path)
                self.assertEqual(cfg.post_norms, arch == "gemma2", path)
                self.assertEqual(cfg.final_softcap, 30.0 if gemma else 0.0,
                                 path)
                self.assertEqual(cfg.attn_softcap,
                                 50.0 if arch == "gemma2" else 0.0, path)
                if arch == "gemma2":
                    # query_pre_attn_scalar=64 overrides 1/sqrt(head_dim)
                    self.assertAlmostEqual(cfg.attn_scale, 1.0 / 8.0,
                                           places=6)
                    self.assertEqual(cfg.sliding_window, 64, path)
                    # llm.c-style context cap at the sliding window
                    self.assertEqual(cfg.ctx_len, 64, path)
                else:
                    self.assertIsNone(cfg.attn_scale, path)
                    self.assertEqual(cfg.ctx_len, 128, path)

    def test_weights_identical_across_formats(self):
        for arch in ARCHES:
            ref = helpers.make_fixtures.make_weights(arch)
            for path in arch_paths(arch):
                _, weights = load_model(path)
                self.assertEqual(set(weights), set(ref), (arch, path))
                for name, (shape, vals) in ref.items():
                    t = weights[name]
                    self.assertEqual(tuple(t.shape), shape,
                                     (arch, path, name))
                    for a, b in zip(t.reshape(-1).tolist(), vals):
                        self.assertAlmostEqual(a, b, places=6,
                                               msg=(arch, path, name))


class TestArchKnownValues(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        helpers.ensure_fixtures()

    def _check(self, arch, path, device="cpu"):
        cfg, weights = load_model(path)
        model = LlamaModel(cfg, weights, device)
        bm, seq, entry = prefill_entry(model, IDS)
        got = model.execute([entry]).select(0, 0).tolist()
        want = helpers.ref_logits(IDS, rope_style="neox", arch=arch)
        self.assertEqual(len(got), cfg.n_vocab)
        for a, b in zip(got, want):
            self.assertAlmostEqual(a, b, delta=1e-3)
        return model, bm, seq

    def test_logits_match_reference(self):
        for arch in ARCHES:
            for path in arch_paths(arch):
                self._check(arch, path)

    def test_kuda_matches_cpu(self):
        for arch in ARCHES:
            path = arch_paths(arch)[2]        # GGUF
            cfg, weights = load_model(path)
            rows = {}
            for device in ("cpu", "kuda"):
                model = LlamaModel(cfg, weights, device)
                bm, seq, entry = prefill_entry(model, IDS)
                rows[device] = model.execute([entry]).select(0, 0).tolist()
            for a, b in zip(rows["cpu"], rows["kuda"]):
                self.assertAlmostEqual(a, b, delta=1e-3)

    def test_gemma2_decode_step_matches_reference(self):
        # exercises the attention softcap on the decode (t==1) path
        model, bm, seq = self._check("gemma2", arch_paths("gemma2")[2])
        seq.num_computed_tokens = len(IDS)
        nxt = 42
        seq.tokens.append(nxt)
        slots = bm.append_slots(seq, 1)
        de = ScheduledEntry(seq, [nxt], [len(IDS)], slots, False)
        got = model.execute([de]).select(0, 0).tolist()
        want = helpers.ref_logits(IDS + [nxt], rope_style="neox",
                                  arch="gemma2")
        for a, b in zip(got, want):
            self.assertAlmostEqual(a, b, delta=1e-3)


class TestArchGenerate(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        helpers.ensure_fixtures()

    def test_greedy_deterministic(self):
        for arch in ARCHES:
            llm = LLM(arch_paths(arch)[0], device="cpu")
            params = SamplingParams(temperature=0.0, max_tokens=8)
            outs = llm.generate(["Hello", "Hi there"], params)
            self.assertEqual(len(outs), 2)
            for out in outs:
                self.assertTrue(out.outputs[0].token_ids)
            again = llm.generate(["Hello", "Hi there"], params)
            for a, b in zip(outs, again):
                self.assertEqual(a.outputs[0].token_ids,
                                 b.outputs[0].token_ids, arch)


class TestArchChat(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        helpers.ensure_fixtures()

    def test_gemma_chat_template(self):
        for arch in ("gemma", "gemma2"):
            tok = get_tokenizer(arch_paths(arch)[2], arch)
            prompt = tok.chat([{"role": "user", "content": "hi"}])
            self.assertIn("<start_of_turn>user\nhi<end_of_turn>", prompt)
            self.assertTrue(prompt.endswith("<start_of_turn>model\n"))

    def test_phi3_chat_template(self):
        tok = get_tokenizer(arch_paths("phi3")[2], "phi3")
        prompt = tok.chat([{"role": "user", "content": "hi"}])
        self.assertIn("<|user|>\nhi<|end|>", prompt)
        self.assertTrue(prompt.endswith("<|assistant|>\n"))


if __name__ == "__main__":
    unittest.main()