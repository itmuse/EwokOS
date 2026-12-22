#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
out=$(mktemp -d "${TMPDIR:-/tmp}/touch-cadence.XXXXXX")
trap 'rm -rf "$out"' EXIT
"${HOST_CC:-cc}" -std=c99 -O2 -Wall -Wextra -Werror -I. -DSENSOR_HOST_TEST \
    tests/cadence_test.c himax_touch.c himax/hx_algo.c himax/himax_protocol.c -o "$out/cadence"
"$out/cadence"
