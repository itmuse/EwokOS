#ifndef GAOKUN3_HIMAX_NATIVE_TRANSPORT_H
#define GAOKUN3_HIMAX_NATIVE_TRANSPORT_H
#include "himax/himax_protocol.h"

#include <stdbool.h>
void gaokun_himax_request_dma(void);
void gaokun_himax_request_reports(bool test);
void gaokun_himax_manual_reports(void);
/* Only the polling task may touch hardware. IPC merely queues requests. */
int gaokun_himax_start_dma(const char *count);
int gaokun_himax_stop_dma(void);
int gaokun_himax_queue_recovery(void);
int gaokun_himax_service_recovery(bool selector_checked);
int gaokun_himax_verified_report(size_t bytes);
bool gaokun_himax_isolated(void);
bool gaokun_himax_dma_active(void);

/* Open the QUP0 SE6 SPI transport and return the himax device wired to
 * it.  Returns NULL on failure (caller may fall back to GPIO bit-bang). */
himax_dev_t *gaokun_himax_native_open(void);
/* Re-initialise the SPI engine after a cold-boot clock race or a persistent
 * transfer failure; pinmux and IC are left alone. */
himax_dev_t *gaokun_himax_native_reopen(void);
/* Cached diagnostics only; safe before the first successful open. */
void gaokun_himax_transport_status(char *buf, unsigned size);
#endif
