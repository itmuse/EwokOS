#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sys=${ewokos:-../../../../../../..}/system
cc -std=gnu11 -Wall -Wextra -Werror -I. -Itests -I../../../../system/libs/bsp/include \
  -I"$sys/basic/libc/libewoksys/ewoksys/include" \
  -I"$sys/gui/libs/usb/include" -I"$sys/gui/libs/hid/include" \
  tests/msc_test.c msc.c -o "$tmp/msc_test"
"$tmp/msc_test"
