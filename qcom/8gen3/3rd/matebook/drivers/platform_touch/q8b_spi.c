/* GENI FIFO and optional interrupt-driven DMA SPI master for the gaokun3 Himax HX83121A, ported from
 * EwokOS bsp/src/spi.c.  QUP0 SE6 (bus 60, mode 3) replaces the GPIO bit-bang
 * master: a 5132-byte record read drops from ~42.9 ms to ~5.4 ms, which is what
 * lets the touch sampler run at the IC's native frame rate instead of ~8 Hz.
 * The DMA backend is bound by the platform only after IRQ and mapping checks. */
#include "q8b_spi.h"
#include "himax/himax_protocol.h"
#include <string.h>
#include "gaokun_hw.h"

#define GCC_VA           0x5b000000U
#define SE_VA            0x5b100000U
#define WRAPPER_VA       0x5b110000U
#define TLMM_VA          0x58200000U

/* Keep successful process mappings across controller reopens and retry only
 * failed ones. Each VA has its own 64 KiB aligned slot. On a 64 KiB kernel
 * SE6 starts 0x8000 bytes into its page, not at the mapped page base. */
static uintptr_t gcc_base, se_base, wrapper_base, tlmm_base;

static uintptr_t hw_map(uintptr_t *cached, uintptr_t va, uintptr_t pa, unsigned size) {
    if (*cached)
        return *cached;
    unsigned page = hw_page_size();
    if (page != 4096U && page != 16384U && page != 65536U)
        return 0;
    unsigned offset = pa & (page - 1U);
    unsigned span = (size + offset + page - 1U) & ~(page - 1U);
    uintptr_t mapped = hw_device_map(va, pa - offset, span);
    if (mapped)
        *cached = mapped + offset;
    return *cached;
}

uintptr_t gaokun_tlmm_map(void) {
    return hw_map(&tlmm_base, TLMM_VA, 0x0f100000U, 0x300000U);
}

#define ROOT             0x1e868U
#define CLOCK_OFF        (1U << 31)

#define FORCE_DEFAULT    0x020U
#define OUTPUT_CTRL      0x024U
#define CGC_CTRL         0x028U
#define STATUS           0x040U
#define M_CLK            0x048U
#define IF_DISABLE       0x064U
#define FW_REVISION      0x068U
#define CLK_SEL          0x07cU
#define CPHA             0x224U
#define LOOPBACK         0x22cU
#define CPOL             0x230U
#define CS_INVERT        0x24cU
#define CS_SELECT        0x250U
#define BYTE_GRAN        0x254U
#define DMA_MODE         0x258U
#define TRANS_CFG        0x25cU
#define TX_PACK0         0x260U
#define TX_PACK1         0x264U
#define WORD_LEN         0x268U
#define TX_LEN           0x26cU
#define RX_LEN           0x270U
#define RX_PACK0         0x284U
#define RX_PACK1         0x288U
#define M_CMD            0x600U
#define M_CTRL           0x604U
#define M_IRQ            0x610U
#define M_IRQ_EN         0x614U
#define M_CLEAR          0x618U
#define S_CTRL           0x634U
#define S_CLEAR          0x648U
#define TX_FIFO          0x700U
#define RX_FIFO          0x780U
#define TX_STATUS        0x800U
#define RX_STATUS        0x804U
#define TX_WM            0x80cU
#define RX_WM            0x810U
#define RX_RFR           0x814U
#define DMA_TX_CLEAR     0xc44U
#define DMA_RX_CLEAR     0xd44U
#define GSI_EVENT        0xe18U
#define IRQ_EN           0xe1cU
#define HW_PARAM0        0xe24U
#define HW_PARAM1        0xe28U
#define DMA_CFG          0xe30U

#define CMD_DONE         1U
#define CMD_ERRORS       ((7U << 1) | (3U << 24) | (3U << 28))
#define RX_LAST          (1U << 27)
#define RX_WATERMARK     (1U << 26)
#define TX_WATERMARK     (1U << 30)
#define ACTIVE           1U

static int wait_clear(uintptr_t base, unsigned offset, uint32_t bits) {
    for (unsigned i = 0; i < 1000; i++) {
        if (!(hw_rd(base, offset) & bits))
            return 0;
        hw_delay(10);
    }
    return -1;
}

static void vote_clocks(uintptr_t base, unsigned offset, uint32_t mask) {
    uint32_t current = hw_rd(base, offset);
    if ((current & mask) != mask)
        hw_wr(base, offset, current | mask);
}

/* gaokun3 uses QUP0 SE6 (spi@998000).  GCC vote/halt values come from
 * gcc-sc8280xp.c; the QUP0 root/DFS registers are not written because their
 * addresses are unverified on that walk (firmware keeps the clock on).  Pins
 * are TLMM qup6 function 1 (gpio154-157). */
typedef struct {
    const char* name;
    uint32_t bus, se_pa, wrapper_pa;
    uint32_t vote, vote_se;
    uint32_t vote_mask, vote_se_mask;
    const unsigned* gates;
    unsigned gate_count;
    uint32_t root;
    const unsigned* pins;
    const uint8_t* pin_fn;
    uint32_t max_hz;
} q8b_spi_se_t;

static const unsigned gk3_gates[] = { 0x17004, 0x17008, 0x17864 };
static const unsigned gk3_pins[]  = { 154, 155, 156, 157 }; /* MISO,MOSI,CLK,CS */
static const uint8_t gk3_fn[]     = { 1, 1, 1, 1 };

static const q8b_spi_se_t SPIS[] = {
    { "gaokun3-qup0se6", 60, 0x00998000, 0x009c0000,
      0x52008, 0x52008, (1u << 6) | (1u << 7) | (1u << 16), 1u << 16,
      gk3_gates, (unsigned int)(sizeof(gk3_gates) / sizeof(gk3_gates[0])),
      0, gk3_pins, gk3_fn, 12000000 },
};
static const q8b_spi_se_t* spi_se(unsigned bus) {
    for (unsigned i = 0; i < sizeof(SPIS) / sizeof(SPIS[0]); i++)
        if (SPIS[i].bus == bus)
            return &SPIS[i];
    return 0;
}

int q8b_spi_prepare(q8b_spi_t* spi, unsigned bus, unsigned speed_hz) {
    if (!spi)
        return -1;
    memset(spi, 0, sizeof(*spi));
    spi->stage = "arguments";
    const q8b_spi_se_t* se = spi_se(bus);
    if (!se || speed_hz == 0 || speed_hz > se->max_hz)
        return -1;
    spi->requested_hz = speed_hz;
    spi->stage = "gcc-map";
    spi->gcc = hw_map(&gcc_base, GCC_VA, 0x00100000U, 0x100000U);
    if (!spi->gcc)
        return -1;

    /* These votes are shared with other QUP users. Never reset the QUP
     * wrapper or replace a whole vote register, and never disable on exit. */
    spi->stage = "qup-clocks";
    vote_clocks(spi->gcc, se->vote, se->vote_mask);
    for (unsigned i = 0; i < se->gate_count; i++) {
        /* M/S AHB use hardware clock gating (CBCR bit 1); CLOCK_OFF can
         * describe an idle bus even with a valid vote.  An access wakes the
         * clock on demand, so skip the halt check in that mode. */
        bool ms_ahb = (i < 2);
        if (ms_ahb && (hw_rd(spi->gcc, se->gates[i]) & 2U))
            continue;
        if (wait_clear(spi->gcc, se->gates[i], CLOCK_OFF) != 0)
            return -1;
    }
    spi->stage = "se-clock";
    vote_clocks(spi->gcc, se->vote_se, se->vote_se_mask);
    if (se->gate_count > 0 &&
            wait_clear(spi->gcc, se->gates[se->gate_count - 1], CLOCK_OFF) != 0)
        return -1;

    spi->stage = "clock-source";
    /* Firmware keeps the clock on; do not write unverified root/DFS registers
     * on this SE walk.  Source stays 19.2 MHz. */
    spi->source_hz = 19200000U;
    spi->stage = "clocks-ready";
    return 0;
}

/* Drop any RX words a command left behind.  A leftover word shifts the next
 * command's data by one byte pair, so every transfer ends with an empty RX
 * FIFO. */
static void flush_rx(q8b_spi_t* spi) {
    for (unsigned i = 0; i < spi->rx_depth; i++) {
        if (!(hw_rd(spi->se, RX_STATUS) & 0x1ffffffU))
            break;
        (void)hw_rd(spi->se, RX_FIFO);
    }
}

static int abort_command(q8b_spi_t* spi) {
    if (hw_rd(spi->se, STATUS) & ACTIVE) {
        hw_wr(spi->se, M_CTRL, 1U << 2); /* cancel, then bounded abort */
        if (wait_clear(spi->se, STATUS, ACTIVE) != 0) {
            hw_wr(spi->se, M_CTRL, 1U << 1);
            if (wait_clear(spi->se, STATUS, ACTIVE) != 0) {
                spi->ready = false;
                return -1;
            }
        }
    }
    hw_wr(spi->se, TX_WM, 0);
    hw_wr(spi->se, M_CLEAR, 0xffffffffU);
    return 0;
}

static void pinmux(q8b_spi_t* spi, const q8b_spi_se_t* se, bool sw_cs) {
    for (unsigned i = 0; i < 4; i++) {
        unsigned pin = se->pins[i];
        if (sw_cs && i == 3)
            continue;
        unsigned off = pin * 0x1000U;
        uint32_t ctl = hw_rd(spi->tlmm, off);
        /* Clear only the function field this code owns and keep everything
         * else boot firmware programmed.  Pulls are left as they are: the
         * slave's MISO line needs its configured pull to hold a defined level
         * while no one drives it; clearing it made the Himax IC unreachable
         * over GENI (byte-shifted register reads) while bit-bang worked. */
        ctl &= ~(15U << 2);
        ctl |= ((uint32_t)se->pin_fn[i] << 2);
        hw_wr(spi->tlmm, off, ctl);
        (void)hw_rd(spi->tlmm, off);
    }
}

int q8b_spi_open(q8b_spi_t* spi, unsigned bus, unsigned speed_hz, unsigned mode) {
    if (!spi)
        return -1;
    const q8b_spi_se_t* se = spi_se(bus);
    if (!se)
        return -1;
    if (mode & ~(15U | Q8B_SPI_SW_CS)) {
        memset(spi, 0, sizeof(*spi));
        spi->stage = "mode";
        return -1;
    }
    if (q8b_spi_prepare(spi, bus, speed_hz) != 0)
        return -1;
    spi->stage = "controller-map";
    spi->se = hw_map(&se_base, SE_VA, se->se_pa, 0x4000U);
    spi->wrapper = hw_map(&wrapper_base, WRAPPER_VA, se->wrapper_pa, 0x2000U);
    spi->tlmm = gaokun_tlmm_map();
    if (!spi->se || !spi->wrapper || !spi->tlmm) {
        spi->stage = !spi->se ? "se-map" : !spi->wrapper ? "wrapper-map" : "tlmm-map";
        return -1;
    }
    spi->se_pa = se->se_pa;
    spi->sw_cs = (mode & Q8B_SPI_SW_CS) != 0;

    /* First access to GENI comes only after all GCC gates have acknowledged.
     * Use firmware loaded by UEFI; never load a guessed protocol image. */
    spi->stage = "firmware";
    spi->hw_version = hw_rd(spi->wrapper, 4);
    spi->firmware = hw_rd(spi->se, FW_REVISION);
    if (((spi->firmware >> 8) & 255U) != 1U)
        return -1;
    spi->stage = "fifo-interface";
    if (hw_rd(spi->se, IF_DISABLE) & 1U) {
        spi->stage = "fifo-disabled-requires-gpi";
        return -1;
    }
    uint32_t param = hw_rd(spi->se, HW_PARAM0);
    spi->fifo_depth = (param >> 16) & 63U;
    spi->rx_depth = (hw_rd(spi->se, HW_PARAM1) >> 16) & 63U;
    if (spi->fifo_depth < 4 || spi->fifo_depth > 64 ||
            spi->rx_depth < 4 || spi->rx_depth > 64 ||
            ((param >> 24) & 63U) != 32U)
        return -1;
    unsigned major = (spi->hw_version >> 28) & 15U;
    unsigned minor = (spi->hw_version >> 16) & 0xfffU;
    spi->oversampling = (major == 1 && minor == 0) ? 2U : 1U;
    unsigned divisor = (spi->source_hz + speed_hz * spi->oversampling - 1U) /
            (speed_hz * spi->oversampling);
    if (divisor == 0 || divisor > 4095U)
        return -1;
    spi->speed_hz = spi->source_hz / (divisor * spi->oversampling);
    if (spi->speed_hz > se->max_hz)
        return -1;

    spi->stage = "sequencer-stop";
    if (abort_command(spi) != 0)
        return -1;
    if (hw_rd(spi->se, STATUS) & (1U << 12)) {
        hw_wr(spi->se, S_CTRL, 1U << 1);
        if (wait_clear(spi->se, STATUS, 1U << 12) != 0)
            return -1;
    }
    spi->stage = "fifo-init";
    hw_wr(spi->se, GSI_EVENT, 0);
    hw_wr(spi->se, S_CLEAR, 0xffffffffU);
    hw_wr(spi->se, DMA_TX_CLEAR, 0xffffffffU);
    hw_wr(spi->se, DMA_RX_CLEAR, 0xffffffffU);
    hw_wr(spi->se, IRQ_EN, 15U);
    hw_wr(spi->se, CGC_CTRL, hw_rd(spi->se, CGC_CTRL) | 0x7fU);
    hw_wr(spi->se, DMA_CFG, hw_rd(spi->se, DMA_CFG) | 15U);
    hw_wr(spi->se, OUTPUT_CTRL, 0x7fU);
    hw_wr(spi->se, FORCE_DEFAULT, 1);
    hw_wr(spi->se, DMA_MODE, hw_rd(spi->se, DMA_MODE) & ~1U);
    hw_wr(spi->se, M_IRQ_EN, CMD_DONE | CMD_ERRORS | (3U << 4) |
            TX_WATERMARK | RX_WATERMARK | RX_LAST);
    hw_wr(spi->se, RX_WM, spi->rx_depth - 3U);
    hw_wr(spi->se, RX_RFR, spi->rx_depth - 2U);
    /* Four bytes per FIFO word, SPI MSB-first (unlike UART's LSB-first). */
    uint32_t pack0 = (mode & Q8B_SPI_LSB_FIRST) ? 0x0004380eU : 0x0007f8feU;
    uint32_t pack1 = (mode & Q8B_SPI_LSB_FIRST) ? 0x000c3e0eU : 0x000ffefeU;
    hw_wr(spi->se, TX_PACK0, pack0);
    hw_wr(spi->se, TX_PACK1, pack1);
    hw_wr(spi->se, RX_PACK0, pack0);
    hw_wr(spi->se, RX_PACK1, pack1);
    hw_wr(spi->se, BYTE_GRAN, 0);
    hw_wr(spi->se, WORD_LEN, 4); /* 8 minus the hardware minimum of 4 */
    hw_wr(spi->se, CPHA, (mode & Q8B_SPI_CPHA) ? 1U : 0);
    hw_wr(spi->se, CPOL, (mode & Q8B_SPI_CPOL) ? 4U : 0);
    hw_wr(spi->se, LOOPBACK, (mode & Q8B_SPI_LOOPBACK) ? 1U : 0);
    hw_wr(spi->se, CS_SELECT, spi->sw_cs ? 3U : 0U);
    hw_wr(spi->se, CS_INVERT, 0);
    hw_wr(spi->se, TRANS_CFG, hw_rd(spi->se, TRANS_CFG) & ~2U);
    hw_wr(spi->se, CLK_SEL, spi->clock_index);
    hw_wr(spi->se, M_CLK, (divisor << 4) | 1U);
    flush_rx(spi);
    if (hw_rd(spi->se, RX_STATUS) & 0x1ffffffU)
        return -1;
    pinmux(spi, se, (mode & Q8B_SPI_SW_CS) != 0);
    spi->ready = true;
    spi->stage = "ready";
    return 0;
}

/* Move every complete RX word from the FIFO into rx.  RX_STATUS[30:28] is the
 * number of valid bytes in the LAST word; a partial last word still occupies
 * one FIFO read. */
static int drain_rx(q8b_spi_t* spi, uint8_t* rx, size_t len) {
    uint32_t status = hw_rd(spi->se, RX_STATUS);
    unsigned words = status & 0x1ffffffU;
    unsigned tail = 4U;

    if (words > spi->rx_depth)
        return -1;
    if ((status & (1U << 31)) && words) {
        unsigned valid = (status >> 28) & 7U;
        if (valid && valid < 4U)
            tail = valid;
    }
    while (words) {
        uint32_t value = hw_rd(spi->se, RX_FIFO);
        unsigned take = (words == 1U) ? tail : 4U;
        words--;
        if (take > len - spi->received)
            return -1;
        for (unsigned i = 0; i < take; i++)
            rx[spi->received++] = (uint8_t)(value >> (i * 8));
    }
    return 0;
}

int q8b_spi_transfer(q8b_spi_t* spi, const void* tx_data, void* rx_data, size_t len) {
    const uint8_t* tx = tx_data;
    uint8_t* rx = rx_data;
    if (!spi || !spi->ready || (!tx && !rx) || len == 0 || len > Q8B_SPI_MAX_XFER)
        return -1;
    spi->sent = spi->received = 0;
    if (spi->dma.enabled) {
        if (!spi->dma.route_ok)
            return q8b_dma_transfer(spi, tx, rx, len);
        /* Only the validated event-stack wire format uses the IOVA.
         * Register reads, resets and legacy probes keep the FIFO path. */
        bool report = tx && rx && len == HIMAX_BUS_R_HLEN + HIMAX_REPORT_BYTES &&
            tx[0] == HIMAX_SPI_FUNCTION_READ && tx[1] == HIMAX_AHB_ADDR_EVENT_STACK;
        if (q8b_dma_select(spi, !report)) return -1;
        if (report) return q8b_dma_transfer(spi, tx, rx, len);
    }
    spi->stage = "transfer-idle";
    if (hw_rd(spi->se, STATUS) & ACTIVE)
        return -1;
    hw_wr(spi->se, M_CLEAR, 0xffffffffU);
    flush_rx(spi);
    hw_wr(spi->se, TX_WM, 0);
    /* An RX-only command still clocks len bytes, so TX_LEN is set for both
     * directions; the TX FIFO is fed 0xff in that case. */
    hw_wr(spi->se, TX_LEN, len);
    hw_wr(spi->se, RX_LEN, rx ? len : 0);
    /* FIFO full-duplex is opcode 1|2, NOT the GSI opcode named SPI_TX_RX=7. */
    unsigned opcode = (tx ? 1U : 0) | (rx ? 2U : 0);
    hw_wr(spi->se, M_CMD, opcode << 27);
    uint64_t start = hw_time();
    uint64_t budget = ((uint64_t)len * 8000000U / spi->speed_hz) + 20000U;
    spi->stage = "transfer";
    unsigned idle_polls = 0;
    for (unsigned poll = 0; poll < 40000; poll++) {
        uint32_t irq = hw_rd(spi->se, M_IRQ);
        spi->last_irq = irq;
        if (irq & CMD_ERRORS)
            break;
        if (tx && spi->sent < len) {
            unsigned used = hw_rd(spi->se, TX_STATUS) & 0xfffffffU;
            if (used > spi->fifo_depth)
                break;
            unsigned room = spi->fifo_depth - used;
            while (room-- && spi->sent < len) {
                uint32_t value = 0;
                for (unsigned i = 0; i < 4 && spi->sent < len; i++)
                    value |= (uint32_t)tx[spi->sent++] << (i * 8);
                hw_wr(spi->se, TX_FIFO, value);
            }
        } else if (spi->sent < len) {
            /* RX-only: feed the TX FIFO 0xff (idle MOSI level in mode 3) for
             * the whole length so the engine clocks every byte. */
            unsigned used = hw_rd(spi->se, TX_STATUS) & 0xfffffffU;
            if (used > spi->fifo_depth)
                break;
            unsigned room = spi->fifo_depth - used;
            while (room-- && spi->sent < len) {
                uint32_t value = 0;
                for (unsigned i = 0; i < 4 && spi->sent < len; i++)
                    value |= 0xffU << (i * 8);
                hw_wr(spi->se, TX_FIFO, value);
                spi->sent++;
            }
        }
        /* Drain after filling TX so aliased TX/RX buffers remain valid. */
        if (rx) {
            int drained = drain_rx(spi, rx, len);
            if (drained < 0)
                break;
        }
        /* M_CLEAR is write-one-to-clear. Avoid the MMIO write and its
         * synchronization barriers when there is nothing to acknowledge. */
        if (irq)
            hw_wr(spi->se, M_CLEAR, irq);
        if (irq & CMD_DONE) {
            /* CMD_DONE says the last byte was clocked, not that its RX word
             * has landed in the FIFO.  Poll the FIFO for a bounded window
             * before declaring the transfer short, or the last word is lost. */
            if (rx && spi->received < len) {
                for (unsigned settle = 0; settle < 200; settle++) {
                    if (hw_rd(spi->se, RX_STATUS) & 0x1ffffffU)
                        break;
                    hw_delay(1);
                }
            }
            if (rx) {
                int drained = drain_rx(spi, rx, len);
                if (drained < 0)
                    break;
            }
            if ((!tx || spi->sent == len) && (!rx || spi->received == len) &&
                    wait_clear(spi->se, STATUS, ACTIVE) == 0) {
                flush_rx(spi);
                spi->stage = "ready";
                return 0;
            }
            break;
        }
        /* The FIFO needs attention every few microseconds at 9.6 MHz: check
         * the deadline every 16 polls and wait a precise 4 us between polls
         * (hw_delay spins on the fine counter) so each RX word commits before
         * the next drain, without the CPU yield of a syscall sleep. */
        if ((++idle_polls & 15U) == 0U && hw_time() - start >= budget)
            break;
        hw_delay(4);
    }
    spi->last_status = hw_rd(spi->se, STATUS);
    slog("gaokun-spi: xfer fail len=%u sent=%u recv=%u irq=%08x st=%08x "
              "rxs=%08x txs=%08x fd=%u rd=%u stage=%s\n",
              (unsigned)len, (unsigned)spi->sent, (unsigned)spi->received,
              (unsigned)spi->last_irq, (unsigned)spi->last_status,
              (unsigned)hw_rd(spi->se, RX_STATUS),
              (unsigned)hw_rd(spi->se, TX_STATUS),
              (unsigned)spi->fifo_depth, (unsigned)spi->rx_depth,
              spi->stage ? spi->stage : "?");
    (void)abort_command(spi);
    flush_rx(spi);
    /* Stop after any error: no other client may continue a partial command. */
    spi->ready = false;
    spi->stage = "transfer-failed";
    return -1;
}
