/* SPDX-License-Identifier: GPL-2.0-only */
#ifndef GAOKUN_BT_GENI_UART_H
#define GAOKUN_BT_GENI_UART_H
#include <stdint.h>
int gaokun_bt_uart_open(void);
int gaokun_bt_uart_write(const uint8_t *data, unsigned length);
int gaokun_bt_uart_byte(uint8_t *byte);
void gaokun_bt_uart_diagnose(const char *reason);
int gaokun_bt_address(uint8_t address[6]);
/* Only BT_EN (133); WLAN_EN (134), PMR and RPMh remain with pcie.drv. */
void gaokun_bt_reset(int enabled);
#endif
