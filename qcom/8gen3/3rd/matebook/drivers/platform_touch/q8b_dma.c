/* QUP0 SE6 internal DMA, one owner and one outstanding command.
 * Register reference: Linux include/linux/soc/qcom/geni-se.h and
 * drivers/soc/qcom/qcom-geni-se.c (geni_se_{rx,tx}_init_dma). */
#include "q8b_spi.h"
#include "gaokun_hw.h"
#include <string.h>

enum {
    SE_STATUS = 0x040, SE_DMA = 0x258, SE_TX_LEN = 0x26c, SE_RX_LEN = 0x270,
    SE_COMMAND = 0x600, SE_CTRL = 0x604, SE_IRQ = 0x610, SE_MASK = 0x614,
    SE_ACK = 0x618, SE_TOP = 0xe1c, SE_DMA_IF = 0xe20, SE_DEBUG = 0xe40,
    TX_CH = 0xc30, RX_CH = 0xd30,
    CH_PTR = 0, CH_HIGH = 4, CH_ATTR = 8, CH_LEN = 12, CH_IRQ = 16,
    CH_ACK = 20, CH_MASK = 24, CH_COUNT = 36, CH_RESET = 40,
    SE_ERRORS = 0x3e | (3U << 24) | (3U << 28),
    CH_DONE = 1, CH_BUS_ERROR = 4, CH_UNEXPECTED_RESET = 8
};

static bool dma_ranges_ok(uintptr_t a, uintptr_t b, uintptr_t limit) {
    return a && b && !((a | b) & 63U) &&
        a <= limit - (Q8B_SPI_MAX_XFER - 1) &&
        b <= limit - (Q8B_SPI_MAX_XFER - 1) &&
        (a > b ? a - b : b - a) >= Q8B_SPI_MAX_XFER;
}

static bool dma_idle(uintptr_t base) {
    return !(hw_rd(base, SE_STATUS) & 1U) && !(hw_rd(base, SE_DEBUG) & 3U);
}

int q8b_dma_enable(q8b_spi_t *spi, void *tx, void *rx, uint32_t tx_pa,
                   uint32_t rx_pa, int (*wait)(volatile uint32_t *, unsigned)) {
    if (!spi || !spi->ready || !spi->se || !spi->speed_hz ||
        spi->dma.enabled || !wait ||
        !dma_ranges_ok((uintptr_t)tx, (uintptr_t)rx, (uintptr_t)-1) ||
        !dma_ranges_ok(tx_pa, rx_pa, 0xffffffffU) ||
        !(hw_rd(spi->se, SE_DMA_IF) & 1U) || !dma_idle(spi->se))
        return -1;

    uintptr_t base = spi->se;
    uint32_t fifo_mask = hw_rd(base, SE_MASK);
    hw_wr(base, SE_TOP, 0);
    hw_wr(base, SE_MASK, SE_ERRORS | 1U);
    hw_wr(base, SE_DMA, hw_rd(base, SE_DMA) | 1U);
    hw_wr(base, TX_CH + CH_MASK, CH_DONE | CH_BUS_ERROR);
    hw_wr(base, RX_CH + CH_MASK, CH_DONE | CH_BUS_ERROR);
    spi->dma = (q8b_dma_t){ .tx = tx, .rx = rx, .tx_pa = tx_pa, .rx_pa = rx_pa,
                             .wait = wait, .enabled = true, .fifo_mask = fifo_mask };
    return 0;
}

/* Ack only sampled causes. Completion of either channel can arrive first.
 * The handler never copies a frame, allocates, sleeps or retries MMIO. */
bool q8b_dma_irq(q8b_spi_t *spi) {
    if (!spi || !spi->dma.enabled)
        return false;
    q8b_dma_t *d = &spi->dma;
    uintptr_t base = spi->se;
    /* A delayed delivery must not steal CMD_DONE from a polling FIFO
     * command. Outside a submission the level output stays gated. */
    if (!__atomic_load_n(&d->armed, __ATOMIC_ACQUIRE)) {
        hw_wr(base, SE_TOP, 0);
        return false;
    }
    uint32_t m = hw_rd(base, SE_IRQ);
    uint32_t tx = hw_rd(base, TX_CH + CH_IRQ);
    uint32_t rx = hw_rd(base, RX_CH + CH_IRQ);
    /* Both DONEs can be acknowledged just before the engine goes idle.
     * Permit the final gated sample to observe that transition without
     * requiring a third interrupt. Never infer DONE from idle alone. */
    bool cause = (m | tx | rx) != 0;
    if (!cause && !(d->tx_irq & d->rx_irq & CH_DONE)) return false;
    if (m) hw_wr(base, SE_ACK, m);
    if (tx) hw_wr(base, TX_CH + CH_ACK, tx);
    if (rx) hw_wr(base, RX_CH + CH_ACK, rx);
    if (!__atomic_load_n(&d->armed, __ATOMIC_ACQUIRE))
        return false;

    if (cause) d->irqs++;
    d->master |= m;
    d->tx_irq |= tx;
    d->rx_irq |= rx;
    bool bad = (d->master & SE_ERRORS) ||
        ((d->tx_irq | d->rx_irq) & (CH_BUS_ERROR | CH_UNEXPECTED_RESET)) ||
        (d->rx_irq & (1U << 14));
    if (!bad && (!(d->tx_irq & d->rx_irq & CH_DONE) || !dma_idle(base)))
        return false;
    hw_wr(base, SE_TOP, 0);
    __atomic_store_n(&d->armed, false, __ATOMIC_RELEASE);
    __atomic_store_n(&d->done, bad ? 2U : 1U, __ATOMIC_RELEASE);
    return true;
}

static int dma_quarantine(q8b_spi_t *spi, const char *stage) {
    q8b_dma_t *d = &spi->dma;
    uintptr_t base = spi->se;
    hw_wr(base, SE_TOP, 0);
    __atomic_store_n(&d->armed, false, __ATOMIC_RELEASE);
    /* Snapshot pending causes before reset, including undelivered IRQs.
     * Keep these distinct from the ISR's acknowledged bits. */
    d->pending_m = hw_rd(base, SE_IRQ);
    d->pending_tx = hw_rd(base, TX_CH + CH_IRQ);
    d->pending_rx = hw_rd(base, RX_CH + CH_IRQ);
    d->debug = hw_rd(base, SE_DEBUG);
    d->tx_count = hw_rd(base, TX_CH + CH_COUNT);
    d->rx_count = hw_rd(base, RX_CH + CH_COUNT);
    spi->last_irq = d->master;
    spi->last_status = hw_rd(base, SE_STATUS);
    d->faulted = true;
    spi->ready = false;

    d->errors++;
    spi->stage = stage;
    /* Reset requests do not prove the bus has drained. Do not free, reuse
     * or retry these mappings, even when a late DONE interrupt arrives. */
    hw_wr(base, SE_CTRL, 2);
    hw_wr(base, TX_CH + CH_RESET, 1);
    hw_wr(base, RX_CH + CH_RESET, 1);
    return -1;
}

/* Serialized by the SE6 owner. Keep IRQ_EN gated while the FIFO polls
 * M_IRQ, even when the interrupt handler is still registered. */
int q8b_dma_select(q8b_spi_t *spi, bool fifo) {
    if (!spi) return -1;
    q8b_dma_t *d = &spi->dma;
    uintptr_t base = spi->se;
    if (!d->enabled || d->faulted || !d->route_ok) return -1;
    if (__atomic_load_n(&d->armed, __ATOMIC_ACQUIRE) ||
        hw_rd(base, SE_TOP) || !dma_idle(base) || !d->route_ok())
        goto unsafe;
    uint32_t mode = hw_rd(base, SE_DMA);
    if (!!(mode & 1U) == d->fifo) goto unsafe;
    if (fifo == d->fifo) return 0;
    hw_wr(base, SE_MASK, fifo ? d->fifo_mask : SE_ERRORS | 1U);
    hw_wr(base, TX_CH + CH_MASK, fifo ? 0 : CH_DONE | CH_BUS_ERROR);
    hw_wr(base, RX_CH + CH_MASK, fifo ? 0 : CH_DONE | CH_BUS_ERROR);
    hw_wr(base, SE_DMA, fifo ? mode & ~1U : mode | 1U);
    if (!!(hw_rd(base, SE_DMA) & 1U) == fifo || hw_rd(base, SE_TOP) ||
        !dma_idle(base)) goto unsafe;
    d->fifo = fifo;
    return 0;
unsafe:
    /* No command submitted here. Do not reset a possibly foreign engine. */
    hw_wr(base, SE_TOP, 0);
    spi->stage = "dma-mode-unsafe";
    spi->ready = false;
    d->faulted = true;
    d->errors++;
    return -1;
}

static void dma_descriptor(uintptr_t base, unsigned channel, uint32_t addr, size_t len) {
    hw_wr(base, channel + CH_PTR, addr);
    hw_wr(base, channel + CH_HIGH, 0);
    hw_wr(base, channel + CH_ATTR, channel == TX_CH ? 1U : 0U);
    hw_wr(base, channel + CH_LEN, len);
}

int q8b_dma_transfer(q8b_spi_t *spi, const void *tx, void *rx, size_t len) {
    if (!spi || !spi->dma.enabled || spi->dma.faulted || (!tx && !rx) ||
        !len || len > Q8B_SPI_MAX_XFER)
        return -1;
    q8b_dma_t *d = &spi->dma;
    uintptr_t base = spi->se;
    d->requested = (uint32_t)len;
    if (!dma_idle(base) || !(hw_rd(base, SE_DMA) & 1U))
        return dma_quarantine(spi, "dma-not-idle");
    spi->stage = "dma-transfer";
    if (tx) memcpy(d->tx, tx, len);
    else memset(d->tx, 0xff, len);
    hw_wr(base, SE_ACK, 0xffffffffU);
    hw_wr(base, TX_CH + CH_ACK, 0xffffffffU);
    hw_wr(base, RX_CH + CH_ACK, 0xffffffffU);
    d->entries = d->master = d->tx_irq = d->rx_irq = 0;
    __atomic_store_n(&d->done, 0U, __ATOMIC_RELAXED);
    hw_wr(base, SE_TX_LEN, len);
    hw_wr(base, SE_RX_LEN, len);
    /* Keep the interrupt output gated until all writes are committed.
     * hw_wr orders TX stores before descriptor ownership passes to GENI. */
    /* spi-geni-qcom starts the full-duplex command first. RX is ready
     * before arming TX, whose data supplies the clocks. */
    hw_wr(base, SE_COMMAND, 3U << 27);
    dma_descriptor(base, RX_CH, d->rx_pa, len);
    dma_descriptor(base, TX_CH, d->tx_pa, len);
    __atomic_store_n(&d->armed, true, __ATOMIC_RELEASE);
    hw_wr(base, SE_TOP, 7U);
    unsigned wire_us = (uint64_t)len * 8000000U / spi->speed_hz;
    (void)d->wait(&d->done, wire_us + 8000U);
    uint32_t done = __atomic_load_n(&d->done, __ATOMIC_ACQUIRE);
    if (!done && d->route_ok) {
        /* A delayed level IRQ may miss the wait deadline. Gate it before
         * a single final sample on the owner thread. The same completion
         * predicates, count checks and SMMU checks still apply. */
        hw_wr(base, SE_TOP, 0);
        if (!hw_rd(base, SE_TOP)) (void)q8b_dma_irq(spi);
        done = __atomic_load_n(&d->done, __ATOMIC_ACQUIRE);
        if (done == 1) d->late++;
    }
    spi->last_irq = d->master;
    spi->last_status = hw_rd(base, SE_STATUS);
    if (!done) {
        d->timeouts++;
        return dma_quarantine(spi, "dma-timeout");
    }
    if (done != 1 || !dma_idle(base) || hw_rd(base, SE_TOP))
        return dma_quarantine(spi, "dma-irq-error");
    if (hw_rd(base, TX_CH + CH_COUNT) != len ||
        hw_rd(base, RX_CH + CH_COUNT) != len)
        return dma_quarantine(spi, "dma-short");
    if (d->route_ok && !d->route_ok())
        return dma_quarantine(spi, "dma-route-fault");
    /* hw_rd includes an outer-shareable load barrier. */
    if (rx) memcpy(rx, d->rx, len);
    spi->sent = len;
    spi->received = rx ? len : 0;
    d->completed++;
    spi->stage = "ready";
    return 0;
}
