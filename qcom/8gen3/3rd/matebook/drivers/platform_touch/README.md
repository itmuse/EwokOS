# Gaokun3 platform_touch

The Gaokun3 sensor backend publishes complete native-coordinate snapshots via
`q8b_input_touch_frame`. The single-task EwokOS service exposes /dev/touch0.
Only xtouch applies the panel orientation from /etc/x/xtouch-himax.json.

Each record is three native uint16_t words. A header (0x8000, count, 0)
precedes count records (0x8000 | action << 8 | slot, x, y). Actions are
1 press, 2 move, 3 release and 4 cancel. Cancellation must not synthesize
a click. Reused slots are cancelled before the next press. On overflow,
finish any partially read frame, cancel visible contacts and resynchronize
from the latest snapshot. Sensor cancellation discards unstarted frames.

Run `sh tests/run.sh` on the host. On the tablet, `devcmd /dev/touch0 status`
includes pending frames, discarded frames, cancelled contacts and malformed
snapshots. Readiness and transport counters come from the sensor backend.
