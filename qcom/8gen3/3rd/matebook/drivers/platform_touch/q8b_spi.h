#ifndef GAOKUN3_Q8B_SPI_H
#define GAOKUN3_Q8B_SPI_H

#include <stddef.h>
#include <stdint.h>

#include <stdbool.h>

/* Shared by native pin setup, GENI pinmux and GPIO fallback. */
uintptr_t gaokun_tlmm_map(void);

#define Q8B_SPI_CPHA       1U
#define Q8B_SPI_CPOL       2U
#define Q8B_SPI_LSB_FIRST  4U
#define Q8B_SPI_LOOPBACK   8U
#define Q8B_SPI_MAX_XFER   6144U  /* Himax event-stack frame 5132B + header */
/* Assert chip select from software instead of letting the serial engine drive
 * the CS pad.  The pad is then left as a plain GPIO and the caller is
 * responsible for its level; GENI only owns MISO/MOSI/CLK. */
#define Q8B_SPI_SW_CS      16U

typedef struct {
    void *tx, *rx;
    uint32_t tx_pa, rx_pa;
    int (*wait)(volatile uint32_t *done, unsigned timeout_us);
    volatile uint32_t done;
    uint32_t master, tx_irq, rx_irq;
    uint32_t irqs, completed, errors, timeouts;
    uint32_t requested, tx_count, rx_count, pending_m, pending_tx, pending_rx, debug;
    /* Only the translated Himax binding multiplexes FIFO + DMA. */
    int (*route_ok)(void);
    uint32_t fifo_mask, entries, storms, late;
    bool enabled, faulted, armed, fifo;
} q8b_dma_t;

/* FIFO or IRQ-driven DMA, eight-bit GENI FIFO master for gaokun3 QUP0 SE6 (bus 60, mode 3).
 * One process owns the bus; callers serialize complete transactions.  A
 * transfer asserts CS for all bytes and deasserts it before returning.
 * Buffers may alias.  NULL TX selects RX-only (TX FIFO fed 0xff); NULL RX
 * selects TX-only.  No DMA fallback is performed. */
typedef struct {
    uintptr_t gcc, se, wrapper, tlmm;
    uint32_t se_pa;
    uint32_t source_hz, speed_hz, requested_hz, clock_index;
    uint32_t fifo_depth, rx_depth, oversampling;
    uint32_t hw_version, firmware;
    uint32_t last_irq, last_status;
    size_t sent, received;
    const char* stage;
    q8b_dma_t dma;
    bool ready;
    bool sw_cs;
} q8b_spi_t;

int q8b_spi_prepare(q8b_spi_t* spi, unsigned bus, unsigned speed_hz);
int q8b_spi_open(q8b_spi_t* spi, unsigned bus, unsigned speed_hz, unsigned mode);
int q8b_spi_transfer(q8b_spi_t* spi, const void* tx, void* rx, size_t len);

/* After open, bind two pinned uncached device-visible Q8B_SPI_MAX_XFER
 * buffers and a registered interrupt. Once enabled these are reserved
 * until reboot, including after a timeout. Never reopen a bound controller. */
int q8b_dma_enable(q8b_spi_t *spi, void *tx, void *rx, uint32_t tx_pa,
                   uint32_t rx_pa, int (*wait)(volatile uint32_t *, unsigned));
int q8b_dma_select(q8b_spi_t *spi, bool fifo);
bool q8b_dma_irq(q8b_spi_t *spi);
int q8b_dma_transfer(q8b_spi_t *spi, const void *tx, void *rx, size_t len);

#endif /* GAOKUN3_Q8B_SPI_H */
