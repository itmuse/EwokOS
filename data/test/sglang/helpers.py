"""Shared test helpers: re-export the vLLM suite's fixture generator and
pure-Python reference forward (the SGLang engine runs the same tiny
fixture through the same model executor, so the known-value oracle is
shared, not duplicated).

Layouts: host tests find ../../vLLM/tests next door; the guest copy under
/data/test/sglang finds /data/test/vllm (both suites ship on the data
image).  The vLLM helpers module is loaded under an aliased name to avoid
colliding with this module in sys.modules.
"""

import importlib.util
import os
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TESTS)

VLLM_TESTS = os.path.join(os.path.dirname(ROOT), "vLLM", "tests")
if not os.path.isdir(VLLM_TESTS):
    VLLM_TESTS = "/data/test/vllm"    # guest data-image layout

_spec = importlib.util.spec_from_file_location(
    "_vllm_test_helpers", os.path.join(VLLM_TESTS, "helpers.py"))
_mod = importlib.util.module_from_spec(_spec)
# The guest vLLM helpers insert their own directory at sys.path[0]; that
# would shadow this suite's same-named test_*.py modules during unittest
# discovery, so restore sys.path after loading it.
_saved_path = list(sys.path)
_spec.loader.exec_module(_mod)
sys.path[:] = _saved_path

FIXTURES = _mod.FIXTURES
NPZ = _mod.NPZ
HF = _mod.HF
GGUF = _mod.GGUF
ensure_fixtures = _mod.ensure_fixtures
ref_logits = _mod.ref_logits
make_fixtures = sys.modules["make_fixtures"]