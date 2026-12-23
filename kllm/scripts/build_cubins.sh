#!/bin/sh
# Compile kllm_ops.cubin for Orin Nano (sm_87) with NVIDIA nvcc.
# Runs nvcc directly when available, otherwise through an OrbStack Linux
# machine that mounts the macOS home directory (the local dev flow).
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
src="$here/src/backend/kuda/kllm_ops_all.cu"
out="$here/kllm_ops.cubin"
nvcc=${NVCC:-nvcc}
if [ ! -x "$nvcc" ]; then
    echo "build_cubins: nvcc not found at $nvcc (set NVCC=...)" >&2
    exit 1
fi
if [ "$(uname -s)" = "Darwin" ] && [ -x /usr/local/bin/orb ]; then
    orb -m "${ORB_MACHINE:-debian}" bash -lc \
        "'$nvcc' -arch=sm_87 -cubin -I '$here/include' -o '$out' '$src'"
else
    "$nvcc" -arch=sm_87 -cubin -I "$here/include" -I "$here/../kuda/libs/kuda/ops" -o "$out" "$src"
fi
echo "wrote $out"
