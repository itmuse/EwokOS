#ifndef Q8B_LAB_OPS_H
#define Q8B_LAB_OPS_H
#include <stdint.h>
int lab_se(void);
int lab_soft(void);
int lab_soft10(void);
int lab_scoped(void);
int lab_guard_check(void);
const char *lab_driver_guard(void);
enum { LAB_DMA, LAB_IRQ_MODE, LAB_FIFO, LAB_PANEL_INIT };
int lab_spi(int mode);
int lab_burst(unsigned stop_stage);
int lab_publish(const uint8_t *frame, unsigned size);
int lab_sample(int share);
#endif
