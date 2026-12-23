#!/bin/sh
# Host selftest for projects/SGLang: builds the host _torch/_vllm modules
# through the vLLM subset's script, regenerates the tiny fixtures (shared
# generator), then runs the radix-cache/scheduler/engine unit suites
# against the pure-Python sglang package.  No EwokOS toolchain needed.
#
# PYTHON overrides the interpreter (needs >= 3.10).
set -e
cd "$(dirname "$0")/.."
. scripts/build_host_modules.sh

"$PY" -c "import sys; sys.path.insert(0, 'tests'); import helpers; helpers.ensure_fixtures()"
exec "$PY" -m unittest discover -s tests -p "test_*.py" -v