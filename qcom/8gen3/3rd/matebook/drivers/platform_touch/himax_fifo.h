#ifndef GAOKUN3_HIMAX_FIFO_H
#define GAOKUN3_HIMAX_FIFO_H
#include <stddef.h>
#include <stdint.h>
#include "himax/himax_protocol.h"

/* FIFO transport backend for the native himax bus: wires himax_bus_t.xfer to a
 * full-duplex SPI transfer (q8b_spi_transfer on a bus-60 QUP0 SE6 handle).
 * Frames larger than HIMAX_BUS_MAX_XFER cannot be split because CS must stay
 * asserted for the whole Himax access; the backend refuses them. */
#define HIMAX_BUS_MAX_XFER 6144U

typedef struct {
    int (*transfer)(void* spictx, const void* tx, void* rx, size_t len);
    void* spictx;
    const char* stage;
    uint8_t ready;
} himax_fifo_t;

himax_bus_t himax_fifo_attach(himax_fifo_t* fifo);
int himax_fifo_q8b_spi(void* spictx, const void* tx, void* rx, size_t len);

#endif /* GAOKUN3_HIMAX_FIFO_H */
