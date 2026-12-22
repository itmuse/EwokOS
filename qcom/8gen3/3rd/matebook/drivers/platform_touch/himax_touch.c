/* SPDX-License-Identifier: GPL-2.0 */
/* HX83121A raw-frame solver adapted from EwokOS himaxd. */
#include "sensor.h"
#include "himax/hx_algo.h"
#include "himax_native_transport.h"
#include "input_service.h"
#include <string.h>
#include <stdio.h>

#define NSEC_PER_MSEC 1000000ULL
#define NSEC_PER_SEC 1000000000ULL
#ifdef SENSOR_HOST_TEST
uint64_t sensor_now_ns(void);
void sensor_sleep_ns(uint64_t ns);
void sensor_log(const char *fmt, ...);
#else
#include <ewoksys/kernel_tic.h>
#include <ewoksys/klog.h>
#include <unistd.h>
#define sensor_log slog
static uint64_t sensor_now_ns(void)
{
	uint64_t ns;
	return kernel_tic_nsec(&ns) == 0 ? ns : kernel_tic_ms(0) * NSEC_PER_MSEC;
}
static void sensor_sleep_ns(uint64_t ns)
{
	usleep((unsigned)((ns + 999ULL) / 1000ULL));
}
#endif

#if HIMAX_MAX_TOUCH != TOUCH_MAX_CONTACTS
#error "Tracker and frame capacity must match"
#endif

/* Native QUP0 SE6 reads a ~5 KiB report in ~5.4 ms at 9.6 MHz.
 * Following EwokOS's gap-based sync (sync_irq returns true), leave a 10 ms
 * quiet gap before the next read and validate the complete report checksum.
 */
#define FRAME_PERIOD_NS (10ULL * NSEC_PER_MSEC)
#define RETRY_PERIOD_NS (50ULL * NSEC_PER_MSEC)
#define RETRY_MAX_NS (1000ULL * NSEC_PER_MSEC)
#define RAW_SEL_CHECK_PERIOD_NS (3000ULL * NSEC_PER_MSEC)
#define LIVE_FRAME_TRIES 6U
#define FRAME_RETRY_MAX_EXTRA 6U
#define FRAME_RETRY_GAP_US 8000U
/* Recovery is judged on whole silent iterations, never on individual torn
 * reads: a torn read only means a panel update overtook the transfer. */
#define DEAD_ROUNDS_RECOVER 20U

/* GPIO175 pulses at every frame boundary, including at rest. Without a
 * verified touch-specific wake source keep the quiet gap bounded. The
 * default leaves ~6 ms for one SPI report within a nominal 20 ms scan.
 * Longer intervals trade short taps for power and require explicit opt-in. */
#define IDLE_AFTER_NS (500ULL * NSEC_PER_MSEC)
enum scan_mode { FAST, ADAPTIVE, ECO };
static const char *const mode_names[] = {"fast", "adaptive", "eco"};
static volatile enum scan_mode requested_mode = ADAPTIVE;
static uint64_t quiet_since;
/* Measure the driver portion of a clean no-contact -> contact edge.
 * Hardware scan phase and physical contact time are not observable here. */
static uint64_t blank_start, first_scan_us, first_span_us, first_max_us;
static unsigned first_count, first_over20;
static unsigned first_scan_bins[4], first_span_bins[4];
static unsigned downs, ups, multi_frames, max_contacts;

static unsigned first_bin(uint64_t ns)
{
	return ns < 15 * NSEC_PER_MSEC ? 0 : ns < 18 * NSEC_PER_MSEC ? 1 :
		ns <= 20 * NSEC_PER_MSEC ? 2 : 3;
}
static unsigned gap_us, quiet_skips, backoffs, solve_last_us, bus_faults;
static uint64_t solve_us;

int gaokun_himax_mode(const char *name)
{
	for (unsigned i = 0; name && i < sizeof(mode_names)/sizeof(mode_names[0]); i++) {
		if (!strcmp(mode_names[i], name)) {
			requested_mode = (enum scan_mode)i;
			return 0;
		}
	}
	return -1;
}

static himax_dev_t *panel;
static struct hx_algo solver;
static uint8_t frame[HIMAX_STREAM_BYTES];
static struct input_mt_pos contacts[HIMAX_MAX_TOUCH];
static uint64_t next_poll;
static uint64_t next_raw_sel_check;
static uint8_t ready;
static uint32_t touch_ids[HIMAX_MAX_TOUCH], next_touch_id;
static uint8_t startup_scan_pending;

static uint32_t probe_failures;
static uint32_t silent_rounds;
static uint64_t next_fw_snapshot;
static uint64_t fw_snapshot_start;
static uint8_t upper_signal_seen;
static uint32_t valid_frames, read_rejects, grid_rejects;

/* Status words in a checksum-verified 5060-byte report, following
 * EGoTouchRev Common/include/FrameLayout.h. They require no extra SPI reads. */
static unsigned report_status_word(unsigned word)
{
	unsigned offset = HIMAX_FRAME_READ_BYTES + word * 2U;
	return (unsigned)frame[offset] | ((unsigned)frame[offset + 1U] << 8);
}

/* Read-only diagnostics for the delayed upper-half signal. The idle/AP
 * addresses come from easy-for-gaokun's touch-idle patch; its notes explicitly
 * do not establish those flags' behaviour on this board, so log raw words
 * without interpreting them or writing a presumed wake/calibration command.
 * Run after event delivery, never gate input on a diagnostic register read.
 */
static bool snapshot_fw_state(unsigned upper_signal)
{
	static const uint32_t addresses[] = {
		HIMAX_REG_FW_STATUS, HIMAX_REG_FW_CTRL,
		HIMAX_DSRAM_2ND_FLASH_RELOAD, 0x10007088U, 0x10007fd0U,
		HIMAX_DSRAM_RAW_OUT_SEL,
	};
	uint32_t words[6] = {0};
	unsigned valid = 0;
	uint64_t now = sensor_now_ns();
	unsigned first_upper = upper_signal && !upper_signal_seen;

	if (now < next_fw_snapshot && !first_upper) return false;
	if (first_upper) upper_signal_seen = 1;
	next_fw_snapshot = now + (now - fw_snapshot_start < 120ULL * NSEC_PER_SEC
		? 5000ULL : 30000ULL) * NSEC_PER_MSEC;
	for (unsigned i = 0; i < 6U; i++) {
		uint8_t bytes[4];
		if (himax_reg_read(panel, addresses[i], bytes, sizeof(bytes)) == 0) {
			words[i] = (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
				((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
			valid |= 1U << i;
		}
	}
	sensor_log("gaokun-himax: fw snapshot first_upper=%u ok=%x state=%x ctrl=%x "
		 "reload=%x idle=%x ap=%x raw=%x\n", first_upper, valid,
		 words[0], words[1], words[2], words[3], words[4], words[5]);
	if (panel->report_bytes == HIMAX_REPORT_BYTES)
		sensor_log("gaokun-himax: report status idle=%x shift=%x diag=%x fwreset=%x "
			 "freq=%x tick=%x touch=%x,%x\n", report_status_word(0),
			 report_status_word(2), report_status_word(3), report_status_word(6),
			 report_status_word(8), report_status_word(9),
			 report_status_word(54), report_status_word(55));
	sensor_log("gaokun-himax: acquisition valid=%u read_rejects=%u grid_rejects=%u "
		 "checksum_rejects=%u snapshot_us=%llu\n", valid_frames, read_rejects, grid_rejects,
		 panel->bad_checksums,
		 (unsigned long long)((sensor_now_ns() - now) / 1000ULL));
	return true;
}

/* Firmware reload/re-init can clear this selector while still producing
 * well-formed, unchanging raw frames. Match EwokOS himaxd's low-rate repair;
 * a register I/O failure must not prevent the next frame from being read. */
static bool selector_checked;
static void keep_raw_out_sel(void)
{
	uint64_t now = sensor_now_ns();
	uint8_t current[4];
	static const uint8_t want[4] = { HIMAX_RAW_OUT_SELECT, 0, 0, 0 };

	if (now < next_raw_sel_check) return;
	next_raw_sel_check = now + RAW_SEL_CHECK_PERIOD_NS;
	selector_checked = false;
	if (himax_reg_read(panel, HIMAX_DSRAM_RAW_OUT_SEL, current, sizeof(current)) != 0) {
		sensor_log("gaokun-himax: raw_out_sel read failed\n");
		return;
	}
	if (memcmp(current, want, sizeof(want)) == 0) {
		selector_checked = true;
		return;
	}
	if (himax_reg_write(panel, HIMAX_DSRAM_RAW_OUT_SEL, want, sizeof(want)) != 0) {
		sensor_log("gaokun-himax: raw_out_sel restore failed\n");
		return;
	}
	uint8_t check[4];
	selector_checked = himax_reg_read(panel,HIMAX_DSRAM_RAW_OUT_SEL,check,sizeof(check)) == 0 &&
		!memcmp(check,want,sizeof(want));
	sensor_log("gaokun-himax: raw_out_sel was %02x %02x %02x %02x, restored %02x\n",
		 current[0], current[1], current[2], current[3], HIMAX_RAW_OUT_SELECT);
}

static void reset_solver(void)
{
	memset(&solver, 0, sizeof(solver));
	hx_algo_init_defaults(&solver);
	/* A short tap spans very few frames; the generic two-stage debounce
	 * needs four consecutive frames, so start tracking on the first. */
	solver.debounce_base = 0;
	solver.track_start_debounce = 1;
	solver.track_lost_frames = 2;
	solver.macro_threshold = 600;
	solver.peak_threshold = 600;
}

/* Flat untouched rows are not a transport error. In particular, the panel
 * can return an all-0x8000 idle grid and change only the touched half. Reject
 * torn/implausible packets, not valid touch data with quiet rows. */
static int probe_live_frames(void)
{
	for (unsigned attempt = 0; attempt < LIVE_FRAME_TRIES; attempt++) {
		int rc = himax_read_frame(panel, frame);
		if (rc == HIMAX_FRAME_BUS_ERROR) return rc;
		if (rc == 0 && himax_frame_valid(frame))
			return 0;
		if (attempt + 1 < LIVE_FRAME_TRIES)
			sensor_sleep_ns(20ULL * NSEC_PER_MSEC);
	}
	return -1;
}

/* The boot handoff can stream checksum-valid frames with a silent upper
 * half. In the device log, restart_scan restored full coverage, so run that
 * same sequence once after native pin/SPI setup. Afterwards use EwokOS's
 * live-stream-first probe. Flat rows never trigger another initialization.
 * Mode-select is low before reset (easy-for-gaokun ADR-0003).
 */
static int probe_panel(void)
{
	static const uint8_t raw_out[4] = { HIMAX_RAW_OUT_SELECT, 0, 0, 0 };
	uint8_t status[4];

	if (startup_scan_pending) {
		/* Consume before the attempt: a failed probe/reopen must not turn
		 * this startup action into a reset on every poll. */
		startup_scan_pending = 0;
		sensor_log("gaokun-himax: startup scan reset once\n");
		if (himax_restart_scan(panel) != 0)
			return -1;
		sensor_log("gaokun-himax: startup scan reset complete, checking frames\n");
	}
	if (himax_reg_read(panel, HIMAX_REG_FW_STATUS, status, 4) == 0) {
		sensor_log("gaokun-himax: probe FW state=%02x\n", status[0]);
		if (status[0] == HIMAX_FW_STATE_SAFE_MODE)
			(void)himax_leave_safe_mode(panel);
	}
	if (himax_reg_read(panel, HIMAX_DSRAM_RAW_OUT_SEL, status, 4) == 0 &&
	    memcmp(status, raw_out, 4) != 0) {
		sensor_log("gaokun-himax: probe raw_out_sel=%02x -> %02x\n",
			 status[0], HIMAX_RAW_OUT_SELECT);
		if (himax_reg_write(panel, HIMAX_DSRAM_RAW_OUT_SEL, raw_out, 4) == 0)
			sensor_sleep_ns(20ULL * NSEC_PER_MSEC);
	}
	int rc = probe_live_frames();
	if (rc == HIMAX_FRAME_BUS_ERROR) return rc;
	if (rc == 0) goto ready;

	sensor_log("gaokun-himax: no live records, reopening native SPI\n");
	panel = gaokun_himax_native_reopen();
	if (!panel) return -1;
	rc = probe_live_frames();
	if (rc == HIMAX_FRAME_BUS_ERROR) return rc;
	if (rc == 0) goto ready;
	if (panel->bad_checksums != 0 && panel->report_bytes == 0) {
		panel->stage = "frame-format-unverified";
		sensor_log("gaokun-himax: report checksum unverified short=%x legacy=%x; preserving IC\n",
			 (unsigned)himax_frame_checksum_sum(frame, HIMAX_REPORT_BYTES),
			 (unsigned)himax_frame_checksum_sum(frame, HIMAX_LEGACY_REPORT_BYTES));
		return -1;
	}
	sensor_log("gaokun-himax: no live records after reopen, resetting panel\n");
	if (himax_restart_scan(panel) != 0) return -1;
	rc = probe_live_frames();
	if (rc != 0) return rc;
ready:
	panel->ic_id = HIMAX_IC_ID;
	panel->stage = "live-frame-ok";
	return 0;
}

/* Bounded RAM logging, independent of the decision to report input. Keep the
 * raw row coverage visible even when the solver finds no contact, so the next
 * device test can separate acquisition from detection without suppressing it.
 */
static unsigned log_frame(int count, int stable, int first)
{
	static uint64_t next_signal_log, next_idle_log;
	const uint16_t *g = (const uint16_t *)(frame + HIMAX_STREAM_HEADER_BYTES);
	unsigned peak_row = 0, peak_dev = 0, bottom = 0, top = 0;
	unsigned minimum = 0xffffU, maximum = 0;
	uint64_t rows = 0, now = sensor_now_ns();

	/* Baseline subtraction already collected the two raw maxima. Preserve
	 * first upper-half detection even on frames that are not logged. */
	unsigned upper = solver.raw_dev[1] > 600U;
	if (upper || solver.raw_dev[0] > 600U) {
		if (now < next_signal_log) return upper;
		next_signal_log = now + 200ULL * NSEC_PER_MSEC;
	} else {
		if (now < next_idle_log) return upper;
		next_idle_log = now + 5000ULL * NSEC_PER_MSEC;
	}
	for (unsigned r = 0; r < HIMAX_ROWS; r++) {
		unsigned rowmax = 0;
		for (unsigned c = 0; c < HIMAX_COLS; c++) {
			unsigned value = g[r * HIMAX_COLS + c];
			if (value < minimum) minimum = value;
			if (value > maximum) maximum = value;
			unsigned d = value >= 0x8000U ? value - 0x8000U : 0x8000U - value;
			if (d > rowmax) rowmax = d;
		}
		if (rowmax > peak_dev) { peak_dev = rowmax; peak_row = r; }
		if (rowmax > 600U) rows |= 1ULL << r;
		if (r < HIMAX_ROWS / 2U) { if (rowmax > bottom) bottom = rowmax; }
		else { if (rowmax > top) top = rowmax; }
	}
	sensor_log("gaokun-himax: frame checksum=%u bytes=%u peak_row=%u dev=%u bot_dev=%u "
		 "top_dev=%u rows=%llx range=%04x..%04x contacts=%d stable=%d trk=%d,%d\n",
		 (unsigned)himax_frame_checksum_word(frame), (unsigned)panel->report_bytes,
		 peak_row, peak_dev, bottom, top,
		 (unsigned long long)rows, minimum, maximum, count, stable,
		 first < 0 ? -1 : solver.tracks[first].x,
		 first < 0 ? -1 : solver.tracks[first].y);
	return top > 600U;
}

void gaokun_himax_init(void)
{
	panel = NULL;
	ready = 0;
	memset(touch_ids, 0, sizeof(touch_ids));
	startup_scan_pending = 1;
	blank_start = first_scan_us = first_span_us = first_max_us = 0;
	first_count = first_over20 = 0;
	memset(first_scan_bins, 0, sizeof(first_scan_bins));
	memset(first_span_bins, 0, sizeof(first_span_bins));
	downs = ups = multi_frames = max_contacts = 0;
	quiet_since = 0;
	gap_us = quiet_skips = backoffs = solve_last_us = bus_faults = 0;
	solve_us = 0;
	probe_failures = silent_rounds = 0;
	next_fw_snapshot = 0;
	fw_snapshot_start = sensor_now_ns();
	upper_signal_seen = 0;
	valid_frames = read_rejects = grid_rejects = 0;
	for (uint32_t attempt = 0; attempt < 3U && panel == NULL; attempt++)
		panel = gaokun_himax_native_reopen();
	next_poll = sensor_now_ns();
	if (!panel)
		sensor_log("gaokun-himax: native SPI unavailable, will retry\n");
	if (panel) {
		reset_solver();
		ready = 0;
		memset(touch_ids, 0, sizeof(touch_ids));
		probe_failures = 0;
		silent_rounds = 0;
		next_raw_sel_check = 0;
		next_poll = sensor_now_ns();
	}
}

void gaokun_himax_poll(void)
{
	uint64_t now, retry, report_end = 0;
	int count, stable, first = -1;
	unsigned upper_signal;
	now = sensor_now_ns();
	if (now < next_poll) return;
	enum scan_mode mode = requested_mode;
	if (gaokun_himax_isolated()) goto schedule;
	if (!panel) {
		panel = gaokun_himax_native_reopen();
		if (!panel) {
			probe_failures++;
			goto schedule;
		}
	}
	if (!ready) {
		int rc = probe_panel();
		if (rc == HIMAX_FRAME_BUS_ERROR) goto bus_failed;
		if (rc != 0) {
			probe_failures++;
			if (probe_failures <= 3U ||
			    (probe_failures & (probe_failures - 1U)) == 0U)
				sensor_log("gaokun-himax: probe failed at %s (%u)\n",
					 panel ? panel->stage : "transport-unavailable", probe_failures);
			goto schedule;
		}
		selector_checked = false;
		ready = 1;
		silent_rounds = 0;
		next_raw_sel_check = 0;
		reset_solver();
		sensor_log("gaokun-himax: HX%06x ready report_bytes=%u\n",
			 panel->ic_id, (unsigned)panel->report_bytes);
	}
	keep_raw_out_sel();
	if (gaokun_himax_service_recovery(selector_checked)) goto bus_failed;

	/* Read one checksum-verified record. Misaligned/checksum-bad reads
	 * are retried within the bounded batch; only a whole failed batch counts
	 * towards sustained loss. A verified but implausible grid waits a gap. */
	int got_record = 0;
	uint64_t scan_start = 0;
	unsigned retries = mode != FAST && silent_rounds >= 3 ? 1 : FRAME_RETRY_MAX_EXTRA;
	for (unsigned attempt = 0; attempt <= retries; attempt++) {
		uint16_t checksum_word = 0;
		scan_start = sensor_now_ns();
		int rc = himax_read_frame_synced(panel, frame, HIMAX_STREAM_BYTES, &checksum_word);
		if (rc != 0) {
			read_rejects++;
			if (rc == HIMAX_FRAME_BUS_ERROR) goto bus_failed;
			if (mode != FAST && attempt < retries) {
				backoffs++;
				sensor_sleep_ns(NSEC_PER_MSEC);
			}
			continue;
		}
		if (himax_frame_valid(frame)) {
			if (gaokun_himax_verified_report(panel->report_bytes)) goto bus_failed;
			valid_frames++;
			got_record = 1;
			break;
		}
		grid_rejects++;
		if (attempt < retries)
			sensor_sleep_ns(FRAME_RETRY_GAP_US * 1000ULL);
	}

	if (!got_record) {
		quiet_since = 0;
		silent_rounds++;
		if (silent_rounds == 3U) {
			touch_frame_s cancel = {.timestamp_ms = (uint32_t)(now / NSEC_PER_MSEC),
				.flags = TOUCH_FRAME_CANCEL};
			q8b_input_touch_frame(&cancel);
			memset(touch_ids, 0, sizeof(touch_ids));
			reset_solver();
		}
		if (silent_rounds <= 2U) {
			unsigned sane = 0;
			const uint16_t *grid =
				(const uint16_t *)(frame + HIMAX_STREAM_HEADER_BYTES);
			for (unsigned i = 0; i < HIMAX_PIXELS; i++)
				if (grid[i] >= HIMAX_SANE_LOW && grid[i] <= HIMAX_SANE_HIGH)
					sane++;
			/* Locate the 0xa55a marker (bytes 5a a5) anywhere in the
			 * frame: offset>0 = torn/shifted read (alignment); -1 = no
			 * marker at all = the transfer corrupted/dropped the data. */
			int marker_off = -1;
			for (unsigned i = 0; i + 1 < HIMAX_STREAM_BYTES; i++)
				if (frame[i] == 0x5a && frame[i + 1] == 0xa5) {
					marker_off = (int)i;
					break;
				}
			sensor_log("gaokun-himax: silent %u marker_off=%d "
				 "b0=%x b1=%x grid0=%x sane=%u/%u stage=%s\n",
				 silent_rounds, marker_off,
				 (unsigned)frame[0], (unsigned)frame[1],
				 (unsigned)grid[0], sane, (unsigned)HIMAX_PIXELS,
				 panel->stage ? panel->stage : "?");
		}
		/* Only a sustained run of silent iterations while the bus still
		 * answers means the IC is gone; re-probe (non-destructive first). */
		if (silent_rounds >= DEAD_ROUNDS_RECOVER) {
			sensor_log("gaokun-himax: %u silent rounds, recovering\n",
				 silent_rounds);
			silent_rounds = 0;
			ready = 0;
			reset_solver();
			touch_frame_s empty = {.timestamp_ms = (uint32_t)(now / NSEC_PER_MSEC),
				.flags = TOUCH_FRAME_CANCEL};
			q8b_input_touch_frame(&empty);
			memset(touch_ids, 0, sizeof(touch_ids));
			panel = gaokun_himax_native_reopen();
		}
		goto schedule;
	}
	silent_rounds = probe_failures = 0;
	uint64_t solve_start = sensor_now_ns();
	hx_preprocess_frame(&solver, (const uint16_t *)(frame + HIMAX_STREAM_HEADER_BYTES));
	if (mode != FAST && solver.filtered_max < solver.peak_threshold) {
		solver.zone_count = solver.peak_count = solver.contact_count = 0;
		count = 0;
		quiet_skips++;
	} else {
		hx_detect_macro_zones(&solver);
		hx_reject_palms(&solver);
		hx_detect_peaks(&solver);
		hx_expand_and_resolve(&solver, contacts, &count);
	}
	hx_track_contacts(&solver, contacts, count);
	stable = hx_count_stable_tracks(&solver);
	if (stable > 0 && !solver.touch_active) {
		solver.touch_start_frames++;
		if (solver.touch_start_frames >= solver.track_start_debounce)
			solver.touch_active = true;
	} else if (stable == 0) {
		solver.touch_start_frames = 0;
		solver.touch_active = false;
	}
	if (solver.touch_active) {
		for (int i = 0; i < HIMAX_MAX_TOUCH; i++)
			if (solver.tracks[i].active && solver.tracks[i].debounce == 0) {
				first = i;
				break;
			}
	}
	uint64_t solved = sensor_now_ns();
	uint64_t elapsed_us = solved >= solve_start ? (solved - solve_start) / 1000ULL : 0;
	solve_last_us = elapsed_us > UINT32_MAX ? UINT32_MAX : (unsigned)elapsed_us;
	solve_us += elapsed_us;
	if (count || stable || mode == FAST)
		quiet_since = 0;
	else if (!quiet_since)
		quiet_since = solved;
	upper_signal = log_frame(count, stable, first);
	touch_frame_s touches = {.timestamp_ms =
		(uint32_t)(sensor_now_ns() / NSEC_PER_MSEC)};
	for (uint32_t i = 0; i < HIMAX_MAX_TOUCH; i++) {
		const struct hx_track *track = &solver.tracks[i];
		if (!solver.touch_active || !track->active || track->debounce) {
			if (touch_ids[i]) ups++;
			touch_ids[i] = 0U;
			continue;
		}
		if (!touch_ids[i] || (track->age == 1U && track->missed == 0U)) {
			if (touch_ids[i]) ups++;
			downs++;
			if (++next_touch_id == 0U) ++next_touch_id;
			touch_ids[i] = next_touch_id;
		}
		touches.contacts[touches.count++] = (touch_contact_s){
			.id = touch_ids[i], .slot = i,
			.x = track->x < 0 ? 0 : track->x > 2559 ? 2559 : track->x,
			.y = track->y < 0 ? 0 : track->y > 1599 ? 1599 : track->y,
		};
	}
	if (touches.count > 1) multi_frames++;
	if (touches.count > max_contacts) max_contacts = touches.count;
	q8b_input_touch_frame(&touches);
	if (!touches.count) {
		blank_start = scan_start;
	} else if (blank_start) {
		uint64_t published = sensor_now_ns();
		if (published >= scan_start && scan_start >= blank_start) {
			first_count++;
			first_scan_bins[first_bin(published - scan_start)]++;
			first_span_bins[first_bin(published - blank_start)]++;
			first_scan_us = (published - scan_start) / 1000ULL;
			first_span_us = (published - blank_start) / 1000ULL;
			if (first_span_us > first_max_us)
				first_max_us = first_span_us;
			if (published - blank_start > 20ULL * NSEC_PER_MSEC)
				first_over20++;
		}
		blank_start = 0;
	}

	/* Solve and publication overlap the panel's quiet interval. Any later
	 * register access restarts it, including unsuccessful snapshot reads. */
	if (!snapshot_fw_state(upper_signal) && gaokun_himax_dma_active())
		report_end = solve_start;
	if (gaokun_himax_isolated()) goto bus_failed;
	goto schedule;
bus_failed:
	/* A failed native transfer leaves spi->ready false until reopen.
	 * Release any pending gesture exactly once, then park before probing
	 * again. Reset the exponential delay only after a good live sample. */
	if (ready && silent_rounds < 3U) {
		touch_frame_s cancel = {.timestamp_ms = (uint32_t)(now / NSEC_PER_MSEC),
			.flags = TOUCH_FRAME_CANCEL};
		q8b_input_touch_frame(&cancel);
	}
	memset(touch_ids, 0, sizeof(touch_ids));
	blank_start = quiet_since = silent_rounds = ready = 0;
	panel = NULL;
	probe_failures++;
	backoffs++;
	bus_faults++;
schedule:
	/* Failures and backoff always start at the end of the iteration. */
	retry = RETRY_PERIOD_NS;
	if (probe_failures > 1U)
		retry <<= probe_failures < 6U ? probe_failures - 1U : 5U;
	if (retry > RETRY_MAX_NS) retry = RETRY_MAX_NS;
	uint64_t end = sensor_now_ns();
	uint64_t gap = gaokun_himax_isolated() ? RETRY_MAX_NS : ready ? FRAME_PERIOD_NS : retry;
	if (ready && mode != FAST && quiet_since && end >= quiet_since && end - quiet_since >= IDLE_AFTER_NS)
		/* Retain adaptive solver skipping with the shorter DMA cadence. */
		gap = (mode == ECO ? 30ULL : gaokun_himax_dma_active() ? 10ULL : 14ULL) * NSEC_PER_MSEC;
	gap_us = (unsigned)(gap / 1000ULL);
	uint64_t anchor = report_end && report_end <= end && gap == FRAME_PERIOD_NS ?
		report_end : end;
	next_poll = anchor + gap;
}

unsigned gaokun_himax_delay_us(void)
{
	uint64_t now = sensor_now_ns();
	return now >= next_poll ? 0U : (unsigned)((next_poll - now + 999ULL) / 1000ULL);
}

void gaokun_himax_status(char *buf, unsigned size)
{
	if (!buf || !size) return;
	snprintf(buf, size, "ready %u stage %s report_bytes %u valid %u read_rejects %u "
		 "grid_rejects %u bad_checksums %u silent_rounds %u probe_failures %u\n"
			 "mode=%s gap_us=%u quiet_skips=%u backoffs=%u solve_us=%llu solve_last_us=%u bus_faults=%u\n"
		 "first_count=%u first_scan_us=%llu first_span_us=%llu first_max_us=%llu first_over20=%u\n"
		 "scan_bins=%u,%u,%u,%u span_bins=%u,%u,%u,%u downs=%u ups=%u multi_frames=%u max_contacts=%u\n",
		 (unsigned)ready, panel && panel->stage ? panel->stage : "transport-unavailable",
		 panel ? (unsigned)panel->report_bytes : 0U, valid_frames, read_rejects,
		 grid_rejects, panel ? panel->bad_checksums : 0U, silent_rounds, probe_failures,
			 mode_names[requested_mode], gap_us, quiet_skips, backoffs,
		 (unsigned long long)solve_us, solve_last_us, bus_faults,
		 first_count, (unsigned long long)first_scan_us, (unsigned long long)first_span_us,
		 (unsigned long long)first_max_us, first_over20,
		 first_scan_bins[0], first_scan_bins[1], first_scan_bins[2], first_scan_bins[3],
		 first_span_bins[0], first_span_bins[1], first_span_bins[2], first_span_bins[3],
		 downs, ups, multi_frames, max_contacts);
}
