/* Native-SPI transport backend for the gaokun3 Himax driver: QUP0 SE6 (bus 60,
 * mode 3) FIFO or IRQ-driven DMA master instead of the GPIO bit-bang master.  Probe, raw frame
 * read and hx_algo solving are unchanged; only the bus xfer is swapped.
 * Ported from EwokOS himax_native_transport.c. */
#include "himax_native_transport.h"
#include "himax_gpio.h"
#include "lab_ops.h"
#include "himax_fifo.h"
#include "q8b_platform.h"
#include "q8b_smmu.h"
#include <string.h>
#include <stdio.h>
#include "gaokun_hw.h"

/* 9.6 MHz is the fast end of the QUP0 SE6 divider from the 19.2 MHz source and
 * well under the IC's 12.5 MHz rating.  The record read dominates everything:
 * 5132 bytes took ~42.9 ms at 960 kHz (bit-bang) and ~5.4 ms here. */
#define Q8B_HIMAX_SPI_HZ 9600000u

static q8b_spi_t _spi;
static himax_fifo_t _fifo;
static uint8_t _opened;
static unsigned opens;
static bool dma_requested, report_mode, test_mode, enable_pending, changing_route;
enum recovery_state { NORMAL, QUEUED, VERIFY_FIFO, VERIFY_DMA, RECOVERED, FAILED };
static unsigned recovery;
static unsigned fifo_valid, dma_valid, dma_reports, fifo_short, dma_fallbacks;
static uint64_t requested_at, first_fifo_us, first_dma_us, dma_setup_us;
static uint64_t report_us, report_max_us, recovery_at, recovery_us;
static int dma_setup;
static bool manual;
static const char *blocked = "none";
enum manual_state {
	WAIT_START, START_QUEUED, RUNNING, STOP_QUEUED, CHECK_FIFO,
	BURST_DONE, STOPPED, MANUAL_FAILED
};
static unsigned phase, limit, session_reports, session_valid;
static char route_status[320];

void gaokun_himax_manual_reports(void)
{
	manual = report_mode = test_mode = true;
	requested_at = hw_time();
}

/* Device IPC is serialized. Publish only after validating the entire
 * count. No unrequested route change, including at the first boot frame.
 * A verified finite burst can be followed by one continuous session. */
int gaokun_himax_start_dma(const char *count)
{
	unsigned state = __atomic_load_n(&phase,__ATOMIC_ACQUIRE);
	if (!manual || !fifo_valid || !_spi.ready || _spi.dma.enabled || _spi.dma.faulted ||
	    (state != WAIT_START && !(state == BURST_DONE && !count))) return -1;
	unsigned n = 0;
	if (count) {
		if (*count < '1' || *count > '9') return -1;
		while (*count) {
			if (*count < '0' || *count > '9') return -1;
			n = 10U*n + (unsigned)(*count++ - '0');
			if (n > 1024) return -1;
		}
	}
	limit = n;
	session_reports = session_valid = 0;
	__atomic_store_n(&phase,START_QUEUED,__ATOMIC_RELEASE);
	return 0;
}

int gaokun_himax_stop_dma(void)
{
	unsigned state = RUNNING;
	if (!manual || _spi.dma.faulted) return -1;
	return __atomic_compare_exchange_n(&phase,&state,STOP_QUEUED,false,
		__ATOMIC_ACQ_REL,__ATOMIC_ACQUIRE) ? 0 : -1;
}

void gaokun_himax_request_dma(void)
{
	dma_requested = true;
}

void gaokun_himax_request_reports(bool test)
{
	report_mode = true;
	blocked = "production-quarantine";
	test_mode = test;
	requested_at = hw_time();
}

bool gaokun_himax_isolated(void)
{
	return _spi.dma.faulted;
}

bool gaokun_himax_dma_active(void)
{
	return _spi.dma.enabled && !_spi.dma.faulted;
}

/* One-shot exercise of the real detach / checked FIFO / attach path.
 * Never manufacture a bus error or touch an in-flight descriptor. */
int gaokun_himax_queue_recovery(void)
{
	unsigned state = NORMAL;
	if (!manual || !test_mode || !dma_valid || !gaokun_himax_dma_active()) return -1;
	if (report_mode && (limit || !session_valid || phase != RUNNING)) return -1;
	return __atomic_compare_exchange_n(&recovery,&state,QUEUED,false,
		__ATOMIC_ACQ_REL,__ATOMIC_ACQUIRE) ? 0 : -1;
}

static int detach_reports(void)
{
	if (_spi.dma.faulted) return -1;
	if (!_spi.dma.enabled) return 0;
	changing_route = true;
	int rc = q8b_platform_disable_smmu(&_spi);
	if (!rc) q8b_smmu_status(route_status,sizeof(route_status));
	changing_route = false;
	if (rc || _spi.dma.enabled || _spi.dma.faulted) {
		_spi.dma.faulted = true;
		_spi.ready = false;
		return -1;
	}
	return 0;
}

static int finish_manual(void)
{
	enable_pending = false;
	if (recovery >= QUEUED && recovery <= VERIFY_DMA) recovery = FAILED;
	if (detach_reports()) {
		phase = MANUAL_FAILED;
		return -1;
	}
	phase = CHECK_FIFO;
	return 0;
}

static int attach_reports(void);

/* Called immediately before the normal frame read, after selector maintenance.
 * Snapshot and protocol accesses between polls are still FIFO before attach. */
int gaokun_himax_service_recovery(bool selector_checked)
{
	if (manual && __atomic_load_n(&phase,__ATOMIC_ACQUIRE) == STOP_QUEUED)
		return finish_manual();
	if (selector_checked && enable_pending) return attach_reports();
	if (__atomic_load_n(&recovery,__ATOMIC_ACQUIRE) != QUEUED) return 0;
	recovery_at = hw_time();
	if (!gaokun_himax_dma_active() || detach_reports() || !_spi.ready) {
		recovery = FAILED;
		return -1;
	}
	recovery = VERIFY_FIFO;
	enable_pending = false;
	return 0;
}

/* Called after marker, full checksum and grid validation. Never install
 * a route during initialisation, on a short transfer or a legacy report. */
int gaokun_himax_verified_report(size_t bytes)
{
	if (_spi.dma.faulted) return -1;
	if (bytes != HIMAX_REPORT_BYTES) return 0;
	if (gaokun_himax_dma_active()) {
		if (!dma_valid++ && report_mode) first_dma_us = hw_time() - requested_at;
		if (recovery == VERIFY_DMA) {
			recovery_us = hw_time() - recovery_at;
			recovery = RECOVERED;
		}
		if (report_mode) {
			session_valid++;
			if (limit && session_reports >= limit) return finish_manual();
		}
		return 0;
	}
	if (report_mode) {
		unsigned state = __atomic_load_n(&phase,__ATOMIC_ACQUIRE);
		if (state == CHECK_FIFO)
			phase = limit && session_reports == limit && session_valid ? BURST_DONE : STOPPED;
		if (state == START_QUEUED || recovery == VERIFY_FIFO) enable_pending = dma_requested = true;
	}
	if (!fifo_valid++ && report_mode) first_fifo_us = hw_time() - requested_at;
	return 0;
}

static int attach_reports(void)
{
	enable_pending = false;
	/* Never run VFS or process inspection in IPC. Recheck on every
	 * attachment, including after a successful test recovery detach. */
	const char *reason = manual ? lab_driver_guard() : "production-quarantine";
	if (reason) {
		blocked = reason;
		phase = MANUAL_FAILED;
		dma_fallbacks++;
		if (recovery == VERIFY_FIFO) recovery = FAILED;
		return 0;
	}
	uint64_t start = hw_time();
	changing_route = true;
	dma_setup = q8b_platform_enable_smmu(&_spi);
	if (!_spi.dma.faulted) q8b_smmu_status(route_status,sizeof(route_status));
	changing_route = false;
	dma_setup_us = hw_time() - start;
	if (_spi.dma.faulted || !_spi.ready || (dma_setup && _spi.dma.enabled)) {
		_spi.dma.faulted = true;
		if (recovery == VERIFY_FIFO) recovery = FAILED;
		return -1;
	}
	if (!gaokun_himax_dma_active()) {
		dma_fallbacks++;
		if (report_mode) phase = MANUAL_FAILED;
		if (recovery == VERIFY_FIFO) recovery = FAILED;
	} else {
		if (report_mode && phase == START_QUEUED) phase = RUNNING;
		if (recovery == VERIFY_FIFO) recovery = VERIFY_DMA;
	}
	return 0;
}

static const char *last_failure;

/* Keep lifetime counters outside _spi: a failed transfer can cause reopen.
 * Time the whole command, including any preemption or abort. No extra
 * clock reads, logging or IPC in the latency-sensitive FIFO polling loop. */
static unsigned spi_xfers, spi_errors;
static uint64_t spi_us, spi_last_us, spi_max_us;

static int measured_transfer(void *ctx, const void *tx, void *rx, size_t len)
{
	q8b_spi_t *spi = ctx;
	if (!spi || !spi->ready || spi->dma.faulted)
		return -1;
	/* A torn frame is still a hardware submission. If the last frame
	 * failed checksum, detach before the protocol retries it. */
	if (manual && spi->dma.enabled && limit && session_reports >= limit &&
	    finish_manual()) return -1;
	uint64_t start = hw_time();
	int rc = himax_fifo_q8b_spi(ctx, tx, rx, len);
	uint64_t end = hw_time();
	spi_xfers++;
	if (rc != 0)
		spi_errors++;
	spi_last_us = end >= start ? end - start : 0;
	spi_us += spi_last_us;
	if (spi->dma.enabled && len == HIMAX_BUS_R_HLEN + HIMAX_REPORT_BYTES && !rc) {
		dma_reports++;
		if (report_mode) session_reports++;
		report_us += spi_last_us;
		if (spi_last_us > report_max_us) report_max_us = spi_last_us;
	} else if ((!spi->dma.enabled || report_mode) && len < HIMAX_BUS_R_HLEN + HIMAX_REPORT_BYTES && !rc) fifo_short++;
	if (spi_last_us > spi_max_us)
		spi_max_us = spi_last_us;
	return rc;
}

void gaokun_himax_transport_status(char *buf, unsigned size)
{
	if (!buf || !size)
		return;
	snprintf(buf, size,
		"spi_stage=%s last_failure=%s opens=%u fifo=%s hz=%u fw=0x%x "
		"irq=0x%x status=0x%x tx=%u rx=%u\n"
		"spi_xfers=%u spi_errors=%u spi_us=%llu spi_last_us=%llu spi_max_us=%llu\n"
		"dma_requested=%u dma_setup=%d dma_active=%u dma_faulted=%u "
		"dma_irqs=%u dma_completed=%u dma_timeouts=%u dma_errors=%u dma_tx_irq=%x dma_rx_irq=%x\n"
		"dma_entries=%u dma_storms=%u dma_late=%u\n",
		_spi.stage ? _spi.stage : "not-open",
		last_failure ? last_failure : "none", opens,
		_fifo.stage ? _fifo.stage : "idle", (unsigned)_spi.speed_hz,
		(unsigned)_spi.firmware, (unsigned)_spi.last_irq,
		(unsigned)_spi.last_status, (unsigned)_spi.sent, (unsigned)_spi.received,
		spi_xfers, spi_errors, (unsigned long long)spi_us,
		(unsigned long long)spi_last_us, (unsigned long long)spi_max_us,
		(unsigned)dma_requested, dma_setup, (unsigned)gaokun_himax_dma_active(),
		(unsigned)_spi.dma.faulted, _spi.dma.irqs, _spi.dma.completed,
		_spi.dma.timeouts, _spi.dma.errors, _spi.dma.tx_irq, _spi.dma.rx_irq,
		_spi.dma.entries, _spi.dma.storms, _spi.dma.late);
	if (_spi.dma.faulted) {
		const q8b_dma_t *d = &_spi.dma;
		unsigned used = strlen(buf);
		if (used < size)
			snprintf(buf + used, size - used,
				"dma_req=%u dma_tx_len=%u dma_rx_len=%u dma_debug=%x "
				"pending_m=%x pending_tx=%x pending_rx=%x\n",
				d->requested, d->tx_count, d->rx_count, d->debug,
				d->pending_m, d->pending_tx, d->pending_rx);
	}
	unsigned n = strlen(buf);
	if (n < size)
		snprintf(buf+n,size-n,
			"report_mode=%u test_mode=%u fifo_valid=%u fifo_short=%u dma_reports=%u dma_valid=%u "
			"dma_report_us=%llu dma_report_max_us=%llu dma_fallbacks=%u "
			"first_fifo_us=%llu dma_setup_us=%llu first_dma_us=%llu recovery=%u recovery_us=%llu\n",
			(unsigned)report_mode,(unsigned)test_mode,fifo_valid,fifo_short,dma_reports,dma_valid,
			(unsigned long long)report_us,(unsigned long long)report_max_us,dma_fallbacks,
			(unsigned long long)first_fifo_us,(unsigned long long)dma_setup_us,
			(unsigned long long)first_dma_us,recovery,(unsigned long long)recovery_us);
	n = strlen(buf);
	if (n < size)
		snprintf(buf+n,size-n,"manual=%u phase=%u limit=%u session_reports=%u session_valid=%u dma_blocked=%s\n%s",
			(unsigned)manual,report_mode && _spi.dma.faulted ? MANUAL_FAILED : phase,
			limit,session_reports,session_valid,blocked,changing_route ? "" : route_status);

}

himax_dev_t *gaokun_himax_native_open(void)
{
	if (_spi.dma.faulted)
		return NULL;
	if (_opened && _spi.ready && gaokun_himax_dev()->bus.ctx == &_fifo)
		return gaokun_himax_dev();
	if (_spi.dma.enabled)
		return NULL;
	opens++;
	_opened = 0;
	if (!gaokun_himax_open_native_pins()) {
		last_failure = _spi.stage = "gpio-tlmm-map";
		slog("gaokun-himax: native pin setup failed\n");
		return NULL;
	}
	if (q8b_spi_open(&_spi, 60, Q8B_HIMAX_SPI_HZ,
			 Q8B_SPI_CPHA | Q8B_SPI_CPOL) != 0) {
		last_failure = _spi.stage;
		slog("gaokun-himax: native QUP0 SE6 open failed: %s\n",
			  _spi.stage ? _spi.stage : "?");
		return NULL;
	}
	if (dma_requested && !report_mode && dma_setup == 0) {
		dma_setup = q8b_platform_enable(&_spi);
		if (dma_setup)
			slog("gaokun-himax: SE6 DMA setup failed %d\n", dma_setup);
		if (_spi.dma.faulted)
			return NULL;
	}
	slog("gaokun-himax: native SPI hz=%u se=%08x\n",
		 (unsigned)_spi.speed_hz, (unsigned)_spi.se_pa);
	memset(&_fifo, 0, sizeof(_fifo));
	_fifo.transfer = measured_transfer;
	_fifo.spictx = &_spi;
	_fifo.ready = 1;
	himax_bus_t bus = himax_fifo_attach(&_fifo);
	gaokun_himax_set_xfer(bus.xfer, bus.ctx);
	_opened = 1;
	return gaokun_himax_dev();
}

himax_dev_t *gaokun_himax_native_reopen(void)
{
	if (_opened && (!_spi.ready || (_fifo.stage && strcmp(_fifo.stage, "fifo-ok"))))
		last_failure = _spi.stage;
	/* A protocol-level retry needs a fresh probe, not a new IRQ binding.
	 * A hardware fault may leave DMA outstanding. Preserve its storage and
	 * latch the failure until reboot, even during repeated probe attempts. */
	if (_spi.dma.faulted) return NULL;
	if (report_mode && (phase == RUNNING || phase == STOP_QUEUED || phase == START_QUEUED ||
	               phase == CHECK_FIFO)) {
		phase = MANUAL_FAILED;
		enable_pending = false;
	}
	if (_spi.dma.enabled) {
		if (!report_mode) return gaokun_himax_native_open();
		if (detach_reports()) return NULL;
		dma_fallbacks++;
		enable_pending = false;
	}
	if (recovery == VERIFY_FIFO || recovery == VERIFY_DMA || recovery == QUEUED)
		recovery = FAILED;
	_opened = 0;
	memset(&_spi, 0, sizeof(_spi));
	memset(&_fifo, 0, sizeof(_fifo));
	return gaokun_himax_native_open();
}
