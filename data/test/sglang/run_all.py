"""EwokOS SGLang subset (projects/SGLang) - guest test suite runner.

Run inside the guest:
    /bin/python3 /data/test/sglang/run_all.py

Discovers every test_*.py next to this file and runs them in-process
(no fork/subprocess needed).  Exit code 0 = all pass.  The suite covers
the RadixAttention radix cache (matching, lock refs, dedup, LRU
eviction), the cache-aware LPM scheduler (chunked prefill, retract,
cache-hit re-admission) and end-to-end generate on both the cpu and
kuda devices against the vLLM suite's pure-Python reference forward
(shared fixtures/oracle under /data/test/vllm).

Skipped wholesale when the sglang/vllm packages or the torch/_vllm
extensions are not installed (e.g. a python build without the
PyTorch/vLLM/SGLang projects built).
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

try:
    import torch          # noqa: F401  (the pure-Python package over _torch)
    import _vllm          # noqa: F401  (the GGUF/tokenizer bridge)
    import vllm           # noqa: F401  (the vLLM subset package)
    import sglang         # noqa: F401  (the pure-Python sglang package)
    HAVE_SGLANG = True
except ImportError:
    HAVE_SGLANG = False

if __name__ == "__main__":
    if not HAVE_SGLANG:
        print("sglang/vllm/torch/_vllm not installed - skipping SGLang suite")
        sys.exit(0)
    suite = unittest.defaultTestLoader.discover(HERE, pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)