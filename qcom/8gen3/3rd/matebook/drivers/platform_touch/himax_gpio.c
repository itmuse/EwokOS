/* SPDX-License-Identifier: GPL-2.0 */
/* Gaokun3 HX83121A GPIO SPI transport, adapted from EwokOS himax_gpio.c. */
#include "himax/himax_protocol.h"
#include <stdint.h>
#include <string.h>
#include "q8b_spi.h"
#include "gaokun_hw.h"

#define PIN_MISO 154U
#define PIN_MOSI 155U
#define PIN_CLK 156U
#define PIN_CS 157U
#define PIN_IRQ 175U
#define PIN_RESET 99U
#define PIN_MODE 174U
#define PIN_CTL(pin) ((pin) * 0x1000U)
#define PIN_IO(pin) (PIN_CTL(pin) + 4U)
#define PIN_IN 1U
#define PIN_OUT 2U
#define PIN_OE (1U << 9)

static volatile uint8_t *tlmm;
static uint32_t latch[192];
static himax_dev_t dev;

static uint32_t read32(unsigned off)
{
	uint32_t value = *(volatile uint32_t *)(tlmm + off);
	__asm__ volatile("" ::: "memory");
	return value;
}

static void write32(unsigned off, uint32_t value)
{
	__asm__ volatile("" ::: "memory");
	*(volatile uint32_t *)(tlmm + off) = value;
}

static void pin_level(unsigned pin, bool high)
{
	if (high) latch[pin] |= PIN_OUT;
	else latch[pin] &= ~PIN_OUT;
	write32(PIN_IO(pin), latch[pin]);
}

static void pin_config(unsigned pin, unsigned pull, bool output, bool high)
{
	uint32_t ctl = read32(PIN_CTL(pin));
	ctl &= ~((0xFU << 2) | (0x7U << 6) | 3U | PIN_OE);
	ctl |= pull & 3U;
	if (output) {
		latch[pin] = high ? PIN_OUT : 0;
		write32(PIN_IO(pin), latch[pin]);
		ctl |= PIN_OE;
	}
	write32(PIN_CTL(pin), ctl);
	(void)read32(PIN_CTL(pin));
}

static int spi_transfer(void *ctx, const uint8_t *tx, uint8_t *rx, size_t count)
{
	(void)ctx;
	pin_level(PIN_CS, false);
	for (size_t i = 0; i < count; i++) {
		uint8_t out = tx ? tx[i] : 0xFFU;
		uint8_t in = 0;
		for (unsigned bit = 0; bit < 8; bit++) {
			bool high = (out & (uint8_t)(0x80U >> bit)) != 0;
			if (high != ((latch[PIN_MOSI] & PIN_OUT) != 0))
				pin_level(PIN_MOSI, high);
			pin_level(PIN_CLK, false);
			pin_level(PIN_CLK, true);
			if (rx && (read32(PIN_IO(PIN_MISO)) & PIN_IN))
				in |= (uint8_t)(0x80U >> bit);
		}
		if (rx) rx[i] = in;
	}
	pin_level(PIN_CS, true);
	return 0;
}

static void reset(void *ctx, bool asserted)
{
	(void)ctx;
	pin_level(PIN_RESET, !asserted);
}

static void delay_us(void *ctx, unsigned microseconds)
{
	(void)ctx;
	hw_delay(microseconds);
}

himax_dev_t *gaokun_himax_open(void)
{
	tlmm = (volatile uint8_t *)gaokun_tlmm_map();
	if (!tlmm) return NULL;
	/* Firmware leaves the host interface in I2C mode. Select SPI before reset. */
	pin_config(PIN_MODE, 0, true, false);
	pin_config(PIN_CS, 1, true, true);
	pin_config(PIN_CLK, 1, true, true);
	pin_config(PIN_MOSI, 1, true, true);
	pin_config(PIN_MISO, 1, false, false);
	pin_config(PIN_IRQ, 3, false, false);
	pin_config(PIN_RESET, 0, true, true);
	memset(&dev, 0, sizeof(dev));
	dev.bus.xfer = spi_transfer;
	dev.reset = reset;
	dev.delay_us = delay_us;
	dev.stage = "startup";
	return &dev;
}

himax_dev_t *gaokun_himax_dev(void)
{
	return &dev;
}

/* Native-transport pin setup: host-interface select low, IRQ input and reset
 * released, but NOT the SPI pads — the GENI QUP0 SE6 controller owns
 * gpio154-157 as qup6 function 1 (set by q8b_spi_open's pinmux) and would
 * conflict with bit-bang pin config here.  The xfer is swapped to the FIFO
 * backend right after; reset/delay callbacks are shared with bit-bang. */
int gaokun_himax_open_native_pins(void)
{
	tlmm = (volatile uint8_t *)gaokun_tlmm_map();
	if (!tlmm) return 0;
	pin_config(PIN_MODE, 0, true, false);   /* gpio174 low = SPI */
	pin_config(PIN_IRQ, 3, false, false);   /* gpio175 input */
	pin_config(PIN_RESET, 0, true, true);   /* reset released */
	slog("gaokun-himax: pins mode174 ctl=%x io=%x reset99 ctl=%x io=%x\n",
		 read32(PIN_CTL(PIN_MODE)), read32(PIN_IO(PIN_MODE)),
		 read32(PIN_CTL(PIN_RESET)), read32(PIN_IO(PIN_RESET)));
	dev.bus.xfer = NULL;                    /* native backend sets it */
	dev.bus.ctx = NULL;
	dev.reset = reset;
	dev.delay_us = delay_us;
	dev.hw_ctx = NULL;
	dev.stage = "startup";
	return 1;
}

void gaokun_himax_set_xfer(int (*xfer)(void *, const uint8_t *, uint8_t *, size_t),
			   void *ctx)
{
	dev.bus.xfer = xfer;
	dev.bus.ctx = ctx;
}

/* The panel pulses gpio175 low for ~25 us at each record boundary (~every
 * 8 ms).  Active-low: asserted means the line is currently low. */
int gaokun_himax_irq_asserted(void)
{
	return tlmm && (read32(PIN_IO(PIN_IRQ)) & PIN_IN) == 0U;
}
