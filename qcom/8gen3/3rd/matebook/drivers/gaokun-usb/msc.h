#ifndef GAOKUN3_USB_MSC_H
#define GAOKUN3_USB_MSC_H
#include <bsp/xhci.h>
void gaokun_msc_stats(usbmsc_stats_t *stats);
/* -1: no matching interface, 0: claimed, 1: matching device failed probe. */
int gaokun_msc_probe(xhci_dev_t *dev, const uint8_t *config, uint32_t length);
void gaokun_msc_detach(xhci_dev_t *dev);
uint64_t gaokun_msc_capacity(void);
uint64_t gaokun_msc_read(uint64_t lba, void *buffer, uint32_t sectors);
uint64_t gaokun_msc_write(uint64_t lba, const void *buffer, uint32_t sectors);
#endif
