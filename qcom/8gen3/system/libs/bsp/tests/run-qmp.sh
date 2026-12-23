#!/bin/sh
set -eu
bsp=$(cd "$(dirname "$0")/.." && pwd)
cd "${ewokos:-$bsp/../../../../../..}"
out=$(mktemp -d "${TMPDIR:-/tmp}/qcom8gen3-qmp.XXXXXX")
trap 'rm -rf "$out"' EXIT HUP INT TERM
case $(uname -s) in
    Darwin) gc_sections=-Wl,-dead_strip ;;
    *) gc_sections=-Wl,--gc-sections ;;
esac
${CC:-clang} -DGK_RVN_KB12 -DGK_RVN_HS2 -I system/gui/libs/hid/include -std=c11 -g -O1 -fsanitize=address,undefined \
    -fno-omit-frame-pointer -ffunction-sections -fdata-sections "$gc_sections" \
    -DGK_RVN_QMP -DGK_RVN_MP7 -DGK_RVN_PHYC8=1 \
    -I "$bsp"/include \
    -I "$bsp"/../../../include \
    -I system/gui/libs/usb/include \
    -I system/basic/libc/libewoksys/ewoksys/include \
    -I kernel/kernel/include -I kernel/lib/include \
    -I kernel/platform/aarch64/arch/common/include \
    "$bsp"/tests/qmp_test.c -o "$out/qmp_test"
"$out/qmp_test"
