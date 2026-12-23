#!/bin/sh
set -eu
bsp=$(cd "$(dirname "$0")/.." && pwd)
cd "${ewokos:-$bsp/../../../../../..}"
out=$(mktemp -d "${TMPDIR:-/tmp}/qcom8gen3-typec.XXXXXX")
trap 'rm -rf "$out"' EXIT HUP INT TERM
case $(uname -s) in
    Darwin) gc_sections=-Wl,-dead_strip ;;
    *) gc_sections=-Wl,--gc-sections ;;
esac
run_test() {
    source=$1
    shift
    ${CC:-clang} "$@" -I "$bsp"/../../../include -I system/gui/libs/hid/include -std=c11 -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer \
        -ffunction-sections -fdata-sections "$gc_sections" \
        -I "$bsp"/include \
        -I system/gui/libs/usb/include \
        -I system/basic/libc/libewoksys/ewoksys/include \
        -I kernel/kernel/include -I kernel/lib/include \
        -I kernel/platform/aarch64/arch/common/include \
        "$bsp"/tests/$source.c -o "$out/typec_test"
    "$out/typec_test"
}
run_test typec_test
run_test typec_test -DGK_RVN_KB12 -DGK_RVN_MP7
run_test rvn_test -DGK_RVN_KB12 -DGK_RVN_HS2
run_test rvn_test -DGK_RVN_KB12 -DGK_RVN_HS2 -DGK_RVN_MP7
run_test rvn_test -DGK_RVN_KB12 -DGK_RVN_HS2 -DGK_RVN_MP7 -DGK_RVN_PHYC8=1
