/* Register-level GENI loopback. No device mappings or board code at runtime. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GAOKUN_TOUCH_HW_H
#define slog(...) ((void)0)
static unsigned page, maps, fail_va;
static uint64_t now;
static unsigned hw_page_size(void) { return page; }
static uintptr_t hw_device_map(uintptr_t va, uintptr_t pa, unsigned size);
static uint32_t hw_rd(uintptr_t base, unsigned off);
static void hw_wr(uintptr_t base, unsigned off, uint32_t value);
static void hw_delay(unsigned us) { now += us; }
static uint64_t hw_time(void) { return now; }

#include "../q8b_spi.c"
#include "../q8b_dma.c"
int q8b_platform_enable(q8b_spi_t *spi) { (void)spi; return -1; }
int q8b_platform_enable_smmu(q8b_spi_t *spi) { (void)spi; return -35; }
const char *lab_driver_guard(void) { return NULL; }
int q8b_platform_disable_smmu(q8b_spi_t *spi) { (void)spi; return -2; }
int q8b_smmu_status(char *buf, unsigned size) { return snprintf(buf, size, "smmu=mock"); }
#include "../himax_gpio.c"
#include "../himax_fifo.c"
#include "../himax_native_transport.c"

static uint32_t pins[0x300000 / 4], regs[0x4000 / 4], words[16];
static unsigned head, count, sent, timeout;

static uintptr_t hw_device_map(uintptr_t va, uintptr_t pa, unsigned size) {
    assert(!(va % page) && !(pa % page) && !(size % page));
    maps++;
    if (va == fail_va) return 0;
    if (va == TLMM_VA) {
        assert(pa == 0x0f100000 && size == sizeof(pins));
        return (uintptr_t)pins;
    }
    if (va == SE_VA) {
        assert(pa == (0x998000U & ~(page - 1U)));
        assert(size == (page == 65536U ? page : 0x4000U));
    } else if (va == WRAPPER_VA) {
        assert(pa == 0x9c0000U && size >= 0x2000U);
    } else {
        assert(va == GCC_VA && pa == 0x100000 && size == 0x100000);
    }
    return va;
}

static uint32_t hw_rd(uintptr_t base, unsigned off) {
    if (base == tlmm_base) return pins[off / 4];
    if (base != se_base) return 0;
    switch (off) {
    case FW_REVISION: return 1U << 8;
    case HW_PARAM0: case HW_PARAM1: return (32U << 24) | (16U << 16);
    case M_IRQ: return !timeout && sent >= regs[TX_LEN / 4] ? CMD_DONE : 0;
    case RX_STATUS:
        if (count && sent >= regs[TX_LEN / 4])
            return count | (1U << 31) | ((regs[RX_LEN / 4] % 4U) << 28);
        return count;
    case RX_FIFO:
        assert(count);
        count--;
        return words[head++ % 16];
    default: return regs[off / 4];
    }
}

static void hw_wr(uintptr_t base, unsigned off, uint32_t value) {
    if (base == tlmm_base) pins[off / 4] = value;
    if (base != se_base) return;
    regs[off / 4] = value;
    if (off == M_CMD) sent = head = count = 0;
    if (off == TX_FIFO) {
        assert(count < 16);
        words[(head + count++) % 16] = value;
        sent += 4;
    }
}

static unsigned long long metric(const char *report, const char *key) {
    const char *p = strstr(report, key);
    assert(p);
    return strtoull(p + strlen(key), NULL, 10);
}

int main(void) {
    uint8_t frame[HIMAX_XFER_MAX], copy[sizeof(frame)];
    for (size_t i = 0; i < sizeof(frame); i++) frame[i] = (uint8_t)i;
    memcpy(copy, frame, sizeof(frame));
    char report[640];
    unsigned cycles = 0;
    assert(!gaokun_himax_irq_asserted());
    assert(!gaokun_himax_native_open() && !maps);
    for (page = 4096; page <= 65536; page *= 4) {
        gcc_base = se_base = wrapper_base = tlmm_base = 0;
        maps = 0;
        fail_va = TLMM_VA;
        assert(!gaokun_himax_native_reopen() && maps == 1);
        gaokun_himax_transport_status(report, sizeof(report));
        assert(strstr(report, "spi_stage=gpio-tlmm-map"));
        fail_va = SE_VA;
        assert(!gaokun_himax_native_open() && maps == 5);
        gaokun_himax_transport_status(report, sizeof(report));
        assert(strstr(report, "spi_stage=se-map"));
        fail_va = 0;
        /* First pass exercises default FIFO, later passes force setup
         * rejection before the first transaction and verify fallback. */
        if (page == 16384) gaokun_himax_request_dma();
        if (page == 65536) {
            dma_setup = 0; /* simulate fresh boot with translated DMA */
            gaokun_himax_manual_reports();
        }
        himax_dev_t *d = gaokun_himax_native_open();
        if (page == 65536) {
            assert(!dma_setup && !enable_pending);
            assert(!gaokun_himax_verified_report(HIMAX_REPORT_BYTES));
            assert(!gaokun_himax_start_dma(NULL));
            assert(!gaokun_himax_verified_report(HIMAX_REPORT_BYTES));
            assert(!gaokun_himax_service_recovery(false) && !dma_setup);
            assert(!gaokun_himax_service_recovery(true));
            assert(dma_setup == -35 && !enable_pending && dma_fallbacks == 1);
        }
        assert(d && maps == 6 && _spi.speed_hz == 9600000);
        assert(_spi.se == SE_VA + (0x998000U % page));
        assert(regs[CPOL / 4] == 4 && regs[CPHA / 4] == 1);
        assert(gaokun_himax_native_reopen() == d && maps == 6);
        assert(d->bus.xfer(d->bus.ctx, frame, frame, sizeof(frame)) == 0);
        assert(memcmp(frame, copy, sizeof(frame)) == 0);
        assert(d->bus.xfer(d->bus.ctx, frame, frame, HIMAX_BUS_MAX_XFER + 1) < 0);
        assert(!strcmp(_fifo.stage, "fifo-too-large"));
        timeout = 1;
        now = 0;
        assert(d->bus.xfer(d->bus.ctx, frame, frame, 3) < 0);
        assert(!_spi.ready && now >= 20000 && now < 21000);
        uint64_t failed_at = now;
        assert(d->bus.xfer(d->bus.ctx, frame, frame, 3) < 0);
        assert(now == failed_at);
        timeout = 0;
        assert(gaokun_himax_native_reopen() == d && maps == 6);
        gaokun_himax_transport_status(report, sizeof(report));
        assert(strstr(report, "last_failure=transfer-failed"));
        assert(strstr(report, "dma_active=0"));
        if (page == 16384) assert(strstr(report, "dma_setup=-1"));
        if (page == 65536) assert(strstr(report, "dma_setup=-35"));
        /* Successful loopback and timeout count, rejected oversized and
         * offline requests do not. Totals survive transport re-open. */
        cycles++;
        assert(metric(report, "spi_xfers=") == cycles * 2);
        assert(metric(report, "spi_errors=") == cycles);
        assert(metric(report, "spi_us=") >= cycles * 20000ULL);
        assert(metric(report, "spi_last_us=") >= 20000);
        assert(metric(report, "spi_max_us=") >= metric(report, "spi_last_us="));
        assert(gaokun_himax_open() == d && d->bus.xfer == spi_transfer);
        assert(gaokun_himax_native_open() == d && d->bus.xfer == fifo_dispatch);
        assert(maps == 6);
    }
    _spi.dma.enabled = true;
    _spi.dma.faulted = true;
    assert(!gaokun_himax_native_reopen() && _spi.dma.faulted);
    puts("Gaokun3 GENI mapping, reopen, FIFO loopback and timeout passed");
    return 0;
}
