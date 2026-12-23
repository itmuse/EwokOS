/* SPDX-License-Identifier: GPL-2.0-only */
#ifndef GAOKUN_QCA_UART_PROTOCOL_H
#define GAOKUN_QCA_UART_PROTOCOL_H
#include <stdint.h>

typedef struct {
    uint32_t product, soc;
    uint16_t patch, rom;
} qca_uart_version_s;

typedef struct {
    uint8_t type, header[4], header_used, header_size;
    uint32_t remaining;
    uint16_t used;
    uint8_t event[257];
} qca_h4_s;

/* Complete event=1; IBS wake request=2, sleep=3, wake ack=4. */
int qca_h4_feed(qca_h4_s *rx, uint8_t byte);
int qca_uart_version(const uint8_t *event, unsigned size, qca_uart_version_s *out);
int qca_uart_names(const qca_uart_version_s *version, uint16_t board,
                   char patch[32], char nvm[32]);
int qca_uart_patch(const uint8_t *data, unsigned size,
                   const qca_uart_version_s *version, unsigned *mode);
/* Keep the bootstrap baud (115200), disable IBS/deep sleep for this polled
 * transport. The parser still accepts IBS tokens left by warm firmware. */
/* address is in little-endian HCI order; used only for an NVM placeholder. */
int qca_uart_nvm(uint8_t *data, unsigned size, const uint8_t address[6]);
#endif
