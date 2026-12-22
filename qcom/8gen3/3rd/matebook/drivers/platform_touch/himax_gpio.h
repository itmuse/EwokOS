#ifndef GAOKUN3_HIMAX_GPIO_H
#define GAOKUN3_HIMAX_GPIO_H
#include "himax/himax_protocol.h"
himax_dev_t *gaokun_himax_open(void);
himax_dev_t *gaokun_himax_dev(void);
int gaokun_himax_open_native_pins(void);
void gaokun_himax_set_xfer(int (*xfer)(void *, const uint8_t *, uint8_t *, size_t),
			   void *ctx);
int gaokun_himax_irq_asserted(void);
#endif
