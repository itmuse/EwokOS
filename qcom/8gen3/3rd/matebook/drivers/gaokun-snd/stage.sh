#!/bin/sh
set -eu
adsp=$1/system/firmware/adsp
npu=$1/vendor/firmware/npu
fw=build/etc/firmware
mkdir -p "$fw/adsp" build/usr/lib/dsp
stage() {
    cp "$1" "$2"
    cmp "$1" "$2"
}
stage "$adsp/LICENSE.qcom" "$fw/LICENSE.qcom.txt"
stage "$adsp/qcadsp8280.mbn" "$fw/qcadsp8280.mbn"
for name in RADS.bin adspr.jsn adspua.jsn battmgr.jsn; do
    stage "$adsp/$name" "$fw/adsp/$name"
done
stage "$npu/LICENSE.qcom" build/usr/lib/dsp/LICENSE.qcom.txt
stage "$npu/qccdsp8280.mbn" "$fw/qccdsp8280.mbn"
for name in fastrpc_shell_3 fastrpc_shell_unsigned_3 libc++.so.1 libc++abi.so.1; do
    stage "$npu/$name" "build/usr/lib/dsp/$name"
done
