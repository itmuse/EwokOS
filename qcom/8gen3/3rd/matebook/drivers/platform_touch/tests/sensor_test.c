/* Exercise production SPI framing, startup, solver and loss recovery against
 * a virtual HX83121A. Only time, transport and the downstream sink are fake. */
#include "sensor.h"
#include "input_service.h"
#include "himax_native_transport.h"
#include <assert.h>
#include <stdio.h>

#ifndef SENSOR_REPORT_TEST
static bool dma_active;
bool gaokun_himax_isolated(void) { return false; }
int gaokun_himax_service_recovery(bool selector_checked) { (void)selector_checked; return 0; }
int gaokun_himax_verified_report(size_t bytes) { assert(bytes == HIMAX_REPORT_BYTES); return 0; }
bool gaokun_himax_dma_active(void) { return dma_active; }
#endif
static uint64_t now, publish_ns;
static unsigned resets, reads, delivered, cancels;
#ifndef SENSOR_REPORT_TEST
static unsigned opens;
static bool offline;
#endif
static uint32_t address, selector;
static bool corrupt, fail_spi, spi_latched;
static unsigned failed_transfers, timeouts;
static uint16_t report[HIMAX_REPORT_BYTES / 2U];
static touch_frame_s last;

uint64_t sensor_now_ns(void) { return now; }
void sensor_sleep_ns(uint64_t ns) { now += ns; }
void sensor_log(const char *fmt, ...) { (void)fmt; }

void q8b_input_touch_frame(const touch_frame_s *frame)
{
	now += publish_ns;
	last = *frame;
	delivered++;
	if (frame->flags & TOUCH_FRAME_CANCEL) cancels++;
}

static void reset(void *ctx, bool low)
{
	(void)ctx;
	if (low) { resets++; selector = 0; }
}

static void delay(void *ctx, unsigned us)
{
	(void)ctx;
	now += us * 1000ULL;
}

static int transfer(void *ctx, const uint8_t *tx, uint8_t *rx, size_t len)
{
	(void)ctx;
	if (tx[0] == HIMAX_SPI_FUNCTION_WRITE) {
		if (tx[1] == HIMAX_AHB_ADDR_BYTE_0) {
			assert(len >= 6);
			memcpy(&address, tx + 2, 4);
			if (len == 10 && address == HIMAX_DSRAM_RAW_OUT_SEL)
				memcpy(&selector, tx + 6, 4);
		}
		return 0;
	}
	assert(tx[0] == HIMAX_SPI_FUNCTION_READ);
	memset(rx, 0, len);
	uint8_t *payload = rx + HIMAX_BUS_R_HLEN;
	switch (tx[1]) {
	case HIMAX_AHB_ADDR_CONTI: *payload = HIMAX_AHB_CMD_CONTI; break;
	case HIMAX_AHB_ADDR_INCR4: *payload = HIMAX_AHB_CMD_INCR4; break;
	case HIMAX_AHB_ADDR_RDATA_BYTE_0: {
		uint32_t value = 0;
		if (address == HIMAX_DSRAM_RAW_OUT_SEL) value = selector;
		if (address == HIMAX_DSRAM_2ND_FLASH_RELOAD) value = HIMAX_DSRAM_FW_RELOAD_DONE;
		if (address == HIMAX_REG_FW_STATUS) value = HIMAX_FW_STATE_RUNNING;
		assert(len == HIMAX_BUS_R_HLEN + 4);
		memcpy(payload, &value, 4);
		break;
	}
	case HIMAX_AHB_ADDR_EVENT_STACK:
		assert(len == 5063 && selector == HIMAX_RAW_OUT_SELECT);
		/* Model GENI timeout: the bus then refuses all retries until reopen. */
		if (fail_spi || spi_latched) {
			if (!spi_latched) {
				spi_latched = true;
				timeouts++;
				now += 20000000ULL;
			}
			failed_transfers++;
			return -1;
		}
		memcpy(payload, report, sizeof(report));
		if (corrupt) payload[HIMAX_REPORT_BYTES - 1] ^= 1;
		reads++;
		now += 5400000ULL;
		break;
	default: assert(0);
	}
	return 0;
}

#ifndef SENSOR_REPORT_TEST
himax_dev_t *gaokun_himax_native_reopen(void)
{
	static himax_dev_t dev = {.bus = {.xfer = transfer}, .reset = reset, .delay_us = delay};
	opens++;
	spi_latched = false;
	return offline ? NULL : &dev;
}

#endif
static void bump(int r, int c)
{
	for (int y = -1; y <= 1; y++)
		for (int x = -1; x <= 1; x++)
			report[2 + (r+y)*HIMAX_COLS + c+x] = 0x8000 + (3200 >> (!!x + !!y));
	report[1] = 0;
	for (unsigned i = 2; i < sizeof(report)/2; ++i) report[1] -= report[i];
}

static void step(void)
{
	now += 1000ULL * gaokun_himax_delay_us();
	gaokun_himax_poll();
}

#ifndef SENSOR_REPORT_TEST
int main(void)
{
	report[0] = HIMAX_STREAM_MARKER;
	for (unsigned i = 0; i < HIMAX_PIXELS; i++) report[2+i] = 0x8000;
	char status[768];
	offline = true;
	gaokun_himax_init();
	gaokun_himax_status(status, sizeof(status));
	assert(strstr(status, "mode=adaptive"));
	assert(gaokun_himax_mode("fast") == 0);
	step();
	assert(opens == 4 && resets == 0 && gaokun_himax_delay_us() == 50000);
	offline = false;
	step();
	assert(resets == 1 && reads == 2 && delivered == 1 && !last.count);
	assert(gaokun_himax_delay_us() == 10000);
	now += 9999999ULL;
	gaokun_himax_poll();
	assert(reads == 2 && gaokun_himax_delay_us() == 1);
	step();
	assert(delivered == 2 && !last.count); /* repeated zero checksum */

	bump(8, 9);
	step();
	assert(last.count == 1 && last.contacts[0].id);
	assert(last.contacts[0].x < 600 && last.contacts[0].y < 500);
	uint32_t id = last.contacts[0].id;
	bump(31, 48);
	step();
	assert(last.count == 2 && last.contacts[0].id == id);
	assert(last.contacts[1].id != id && last.contacts[1].x > 1700 && last.contacts[1].y > 1100);
	gaokun_himax_status(status, sizeof(status));
	assert(strstr(status,"downs=2 ups=0 multi_frames=1 max_contacts=2"));
	assert(strstr(status,"scan_bins=1,0,0,0 span_bins=0,0,0,1"));
	unsigned before = reads;
	corrupt = true;
	step(); step();
	assert(reads == before + 14 && cancels == 0);
	step();
	assert(cancels == 1 && !last.count);
	for (unsigned i = 3; i < 20; i++) step();
	assert(cancels == 2 && resets == 1 && gaokun_himax_delay_us() == 50000);
	corrupt = false;
	step();
	assert(resets == 1 && last.count == 2 && last.contacts[0].id != id);

	gaokun_himax_status(status, sizeof(status));
	assert(strstr(status, "ready 1") && strstr(status, "bad_checksums 140"));
	/* Simulate an idle panel, including zero checksum frames. */
	memset(report, 0, sizeof(report));
	report[0] = HIMAX_STREAM_MARKER;
	for (unsigned i = 0; i < HIMAX_PIXELS; i++) report[2+i] = 0x8000;
	gaokun_himax_init();
	assert(gaokun_himax_mode("adaptive") == 0);
	assert(gaokun_himax_mode("invalid") < 0);
	for (unsigned i = 0; i < 50; i++) step();
	assert(gaokun_himax_delay_us() == 14000 && !last.count);
	gaokun_himax_status(status, sizeof(status));
	assert(strstr(status, "mode=adaptive") && strstr(status, "quiet_skips=") && !strstr(status, "quiet_skips=0 "));
	/* Touch immediately after the last empty frame. Allow one full idle
	 * interval plus a simulated 5.4 ms transfer. No debounce grace frame. */
	uint64_t onset = now;
	bump(8, 9);
	step();
	assert(last.count == 1 && now - onset <= 20000000ULL);
	assert(gaokun_himax_delay_us() == 10000);
	/* One-frame tap must release even though the grid returned to baseline. */
	report[1] = 0;
	for (unsigned i = 0; i < HIMAX_PIXELS; i++) report[2+i] = 0x8000;
	for (int i = 0; i < 4; i++) step();
	assert(!last.count && gaokun_himax_delay_us() == 10000);
	for (int i = 0; i < 50; i++) step();
	assert(gaokun_himax_delay_us() == 14000);
	assert(gaokun_himax_mode("eco") == 0);
	for (int i = 0; i < 50; i++) step();
	assert(gaokun_himax_delay_us() == 30000);
	bump(8, 9);
	step();
	assert(last.count && gaokun_himax_delay_us() == 10000);
	/* Three complete damaged batches cancel existing input. Subsequent
	 * silent batches are bounded while the sensor recovers. */
	before = reads;
	unsigned base_cancel = cancels;
	corrupt = true;
	step(); step(); step();
	assert(reads == before + 21 && cancels == base_cancel + 1 && !last.count);
	before = reads;
	step();
	assert(reads == before + 2 && cancels == base_cancel + 1);
	gaokun_himax_status(status, sizeof(status));
	assert(strstr(status, "backoffs=19 "));
	for (int i = 4; i < 20; i++) step();
	assert(reads == before + 34 && cancels == base_cancel + 2);
	assert(gaokun_himax_delay_us() == 50000);
	corrupt = false;
	step();
	assert(last.count == 1 && gaokun_himax_delay_us() == 10000);
	gaokun_himax_status(status, sizeof(status));
	assert(strstr(status, "backoffs=35 ") && strstr(status, "read_rejects 55 "));
	/* A real SPI I/O failure must not run through the checksum retry
	 * batch. Stay cancelled while offline, then deliver the first contact
	 * under a new identity on the first good poll following reopen. */
	const char *modes[] = {"fast", "adaptive", "eco"};
	const unsigned gaps[] = {50000, 100000, 200000, 400000, 800000, 1000000, 1000000};
	for (unsigned m = 0; m < 3; ++m) {
		assert(gaokun_himax_mode(modes[m]) == 0);
		id = last.contacts[0].id;
		base_cancel = cancels;
		const unsigned base_opens = opens, base_resets = resets;
		failed_transfers = timeouts = 0;
		fail_spi = true;
		for (unsigned j = 0; j < sizeof(gaps) / sizeof(gaps[0]); ++j) {
			step();
			assert(timeouts == j+1 && failed_transfers == (j+1)*HIMAX_BUS_RETRY);
			assert(gaokun_himax_delay_us() == gaps[j]);
			assert(opens == base_opens+j && resets == base_resets);
			assert(cancels == base_cancel+1 && !last.count);
			gaokun_himax_status(status, sizeof(status));
			assert(strstr(status, "ready 0"));
			now += gaps[j]*1000ULL - 1;
			gaokun_himax_poll();
			assert(gaokun_himax_delay_us() == 1 && opens == base_opens+j);
		}
		fail_spi = false;
		step();
		assert(last.count == 1 && last.contacts[0].id != id);
		assert(resets == base_resets && gaokun_himax_delay_us() == 10000);
		gaokun_himax_status(status, sizeof(status));
		char faults[32];
		snprintf(faults, sizeof(faults), "bus_faults=%u\n", 7U * (m + 1));
		assert(strstr(status, "ready 1") && strstr(status, faults));
	}
	puts("Gaokun3 tracking, idle cadence, short tap, backoff, cancellation and recovery passed");
	return 0;
}
#endif
