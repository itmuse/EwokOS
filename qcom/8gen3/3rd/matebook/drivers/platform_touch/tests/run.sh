#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
out=$(mktemp -d "${TMPDIR:-/tmp}/platform-touch.XXXXXX")
trap 'rm -rf "$out"' EXIT HUP INT TERM
build_test() {
    name=$1
    shift
    "${HOST_CC:-cc}" -std=c99 -Wall -Wextra -Werror -I. "$@" -o "$out/$name"
    "$out/$name"
}
build_test bridge tests/bridge_test.c frame_queue.c
build_test sensor -DSENSOR_HOST_TEST tests/sensor_test.c himax_touch.c himax/hx_algo.c himax/himax_protocol.c
build_test transport tests/transport_test.c
"${HOST_CC:-cc}" -std=c99 -Wall -Wextra -Werror -I. -DSENSOR_HOST_TEST tests/report_test.c \
    himax_touch.c himax_fifo.c himax/hx_algo.c himax/himax_protocol.c -o "$out/report"
for scenario in production production-test blocked blocked-recovery normal fallback recover detach-failed setup-failed poisoned manual-burst manual-torn manual-stuck manual-stop; do
    "$out/report" "$scenario"
done
"${HOST_CC:-cc}" -std=c99 -Wall -Wextra -Werror -I. tests/dma_test.c -o "$out/dma"
for scenario in smmu-disabled smmu-extended smmu-unmatched smmu-translated smmu-duplicate \
    iova-ok iova-reject iova-poison iova-unsupported iova-noirq iova-rollback \
    iova-storm iova-stuck iova-lost iova-unbind iova-busy iova-drift \
    oom gap high noirq unsupported pinned combined txonly rxonly txfirst active split early bus command short timeout; do
    "$out/dma" "$scenario"
done
"${HOST_CC:-cc}" -std=c99 -Wall -Wextra -Werror -I. tests/smmu_test.c -o "$out/smmu"
for scenario in ok reserved sid sid-high limit masked no-smr no-cb no-map no-s1 no-4k oom unaligned overflow \
    fsr-trans fsr-perm fsr-stall fsr-late claim reject-smr reject-mair stuck refuse-detach owner-changed route-changed share-after-bind; do
    "$out/smmu" "$scenario"
done
"${HOST_CC:-cc}" -std=c99 -Wall -Wextra -Werror -I. -DQ8B_PREFLIGHT tests/smmu_test.c -o "$out/preflight"
"$out/preflight" preflight
build_test replay tests/dma_replay.c
build_test cli_live -DQ8B_LAB tests/lab_cli_test.c
build_test cli_offline -DQ8B_LAB -DQ8B_LAB_OFFLINE tests/lab_cli_test.c
build_test guard tests/lab_guard_test.c
build_test channel tests/channel_test.c frame_queue.c -pthread
build_test sampler -Ihimax tests/lab_sampler_test.c himax/hx_algo.c himax/himax_protocol.c
"${HOST_CC:-cc}" -std=c99 -Wall -Wextra -Werror -I. -DQ8B_LAB tests/smmu_test.c -o "$out/live"
for scenario in snapshot sid-high no-map oom overflow; do
    "$out/live" "$scenario"
done
"${HOST_CC:-cc}" -std=c99 -Wall -Wextra -Werror -I. -DQ8B_LAB -DQ8B_LAB_OFFLINE tests/smmu_test.c -o "$out/offline"
for scenario in cb s2cr route reject-smr ignore-fault sid-high masked reject-s2cr refuse-detach share-after-bind; do
    "$out/offline" "$scenario"
done
"${HOST_CC:-cc}" -std=c99 -Wall -Wextra -Werror -I. -Ihimax tests/lab_spi_test.c himax_fifo.c himax/himax_protocol.c -o "$out/lab-spi"
for scenario in irq poll bind timeout poll-timeout checksum fifo pins fifo-bad fifo-error fifo-short busy unbind panel-ok panel-zero panel-torn panel-bus panel-safe panel-blocked panel-sel \
        burst1 burst2 burst3 burst4 burst5 burst6 burst7 burst8 burst0 burst9 burst-owner burst-bind \
        burst-unbind burst-route burst-guard burst-timeout burst-crc burst-spurious burst-lost \
        burst-publish burst-detach burst-storm burst-missing-irq; do
    "$out/lab-spi" "$scenario"
done
