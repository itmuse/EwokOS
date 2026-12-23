#!/bin/sh
# Sourcable host module build for projects/SGLang.  The sglang package is
# pure Python over the vLLM subset, so this delegates to vLLM's host build
# (_torch with the KUDA CPU sim + _vllm gguf/tok bridge), then puts the
# sglang package itself on PYTHONPATH.  Source it with the cwd at
# projects/SGLang (both callers cd there first).  No EwokOS toolchain
# needed; PYTHON overrides the interpreter (needs >= 3.10).
# NOTE: the vLLM script overwrites ROOT/PY/BUILD; keep our own path in
# SGL_ROOT so the cd back lands here, not in ../vLLM.
SGL_ROOT=$(pwd)
cd ../vLLM || return 1
. scripts/build_host_modules.sh || { cd "$SGL_ROOT"; return 1; }
cd "$SGL_ROOT" || return 1
export PYTHONPATH="$SGL_ROOT:$PYTHONPATH"