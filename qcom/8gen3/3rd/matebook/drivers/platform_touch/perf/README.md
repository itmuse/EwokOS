# Gaokun3 touch CPU sampling

From platform_touch with the arm64 build tree prepared, build the standalone
utility and run its host fixture.

```sh
mkdir -p aarch64/perf
make SRCS=perf/touchcpu.c TARGET=aarch64/perf/touchcpu
cc -std=c99 -Wall -Wextra -Werror perf/test_cpu.c -o aarch64/perf/test_cpu
aarch64/perf/test_cpu
```

On the board use the driver's process PID from ps (exclude xtouch and thread
IDs). Capture the following sequence separately for each run.

```sh
devcmd /dev/touch0 status
sudo /path/to/touchcpu PID 30
devcmd /dev/touch0 status
```

* Allow at least 3 s after any prior activity. Compare the same desktop,
  power state and sampling period. For idle runs verify contact_frames and
  first_count stayed constant where available. Repeat with spaced taps and
  then continuous swipes. Record contact_frames, first_count, first_over20,
  dma_reports, dma_valid, dma_errors, spi_errors and dma_fallbacks as deltas
  where supported. Keep recovery tests separate.
* first_scan_us measures the last initial contact scan through publication.
  first_span_us starts at the preceding empty scan. first_max_us is a
  high-water mark. These exclude the display path and cannot establish the
  physical onset of contact.
* SYS_GET_PROCS refreshes run_usec as microseconds per second over the current
  kernel accounting window. The kernel periodically resets this window
  (nominally every 2 s). The utility samples about every 373 ms and sums
  the process and its live threads before averaging. A mean of 20000 is
  2% of one core. Overlapping windows, short-lived threads, task churn
  and scheduling jitter limit precision. The peak is a sampled rate.
  UUID changes abort the run. The utility never opens the touch device.
