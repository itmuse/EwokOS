/* SPDX-License-Identifier: GPL-2.0-only */
/* WCN6855 UART EDL/TLV protocol, following Linux btqca.c. USB DFU images
 * are a different format and must never be sent through this transport. */
#include "qca_uart_protocol.h"
#include <string.h>

static unsigned le16(const uint8_t *p) { return p[0] | ((unsigned)p[1] << 8); }
static uint32_t le32(const uint8_t *p)
{
    return le16(p) | ((uint32_t)le16(p + 2) << 16);
}

int qca_h4_feed(qca_h4_s *rx, uint8_t byte)
{
    if (!rx->type) {
        if (byte == 0xfd) return 2;
        if (byte == 0xfe) return 3;
        if (byte == 0xfc) return 4;
        if (byte != 2 && byte != 3 && byte != 4 && byte != 5) return 0;
        rx->type = byte;
        rx->header_size = byte == 4 ? 2 : byte == 3 ? 3 : 4;
        rx->header_used = 0;
        rx->used = 0;
        rx->remaining = 0;
        return 0;
    }
    if (rx->header_used < rx->header_size) {
        rx->header[rx->header_used++] = byte;
        if (rx->header_used != rx->header_size) return 0;
        rx->remaining = rx->type == 4 ? rx->header[1] :
                        rx->type == 3 ? rx->header[2] : le16(rx->header + 2);
        if (rx->type == 5) rx->remaining &= 0x3fff; /* HCI ISO length */
        if (rx->type == 4) {
            memcpy(rx->event, rx->header, 2);
            rx->used = 2;
        }
        if (rx->remaining) return 0;
    } else {
        if (rx->type == 4) rx->event[rx->used++] = byte;
        if (--rx->remaining) return 0;
    }
    int event = rx->type == 4;
    rx->type = 0;
    return event;
}

int qca_uart_version(const uint8_t *e, unsigned size, qca_uart_version_s *v)
{
    if (!e || !v || size != 20 || e[0] != 0x0e || e[1] != 18 ||
        e[3] != 0 || e[4] != 0xfc || e[5] || e[6] != 0x19) return -1;
    /* WCN3991+ inserts one byte before the version structure. Linux btqca
     * skips it (edl->data + 1); it is not another HCI status byte and need
     * not be zero. The actual status is already checked at e[5]. */
    v->product = le32(e + 8);
    v->patch = le16(e + 12);
    v->rom = le16(e + 14);
    v->soc = le32(e + 16);
    return v->soc && v->rom ? 0 : -1;
}

static void hex_byte(char *out, unsigned byte)
{
    static const char hex[] = "0123456789abcdef";
    out[0] = hex[(byte >> 4) & 15]; out[1] = hex[byte & 15];
}

int qca_uart_names(const qca_uart_version_s *v, uint16_t board,
                   char patch[32], char nvm[32])
{
    unsigned rom = ((v->rom & 0x0f00) >> 4) | (v->rom & 15);
    /* Only the UART 2.1 images shipped and checked by this port. Refuse
     * another ROM instead of loading a similarly named USB/QCA2066 image. */
    if (rom != 0x21 || v->product != 0x13) return -1;
    strcpy(patch, "wcnhpbtfw21.tlv");
    strcpy(nvm, "wcnhpnv21");
    unsigned n = 9;
    if ((v->soc & 0xff00) == 0x1200) nvm[n++] = 'g';
    if (board && board != 0xffff) {
        nvm[n++] = '.'; nvm[n++] = 'b';
        if (board > 255) {
            if (board > 4095) nvm[n++] = "0123456789abcdef"[board >> 12];
            nvm[n++] = "0123456789abcdef"[(board >> 8) & 15];
        }
        hex_byte(nvm + n, board); n += 2;
    } else {
        memcpy(nvm + n, ".bin", 4); n += 4;
    }
    nvm[n] = 0;
    return 0;
}

int qca_uart_patch(const uint8_t *data, unsigned size,
                   const qca_uart_version_s *v, unsigned *mode)
{
    if (!data || !v || !mode || size < 28 || data[0] != 1 ||
        (le32(data) >> 8) != size - 4 || le16(data + 16) != v->product ||
        le16(data + 18) != v->rom || data[14] > 3) return -1;
    *mode = data[14];
    return 0;
}

static int placeholder(const uint8_t *address)
{
    static const uint8_t default_address[6] = {0xad, 0x5a, 0, 0, 0, 0};
    unsigned zero = 0, ones = 0;
    for (unsigned i = 0; i < 6; i++) { zero |= address[i]; ones |= address[i] ^ 255; }
    return !zero || !ones || !memcmp(address, default_address, 6);
}

int qca_uart_nvm(uint8_t *data, unsigned size, const uint8_t address[6])
{
    unsigned start = 4, end, pos;
    int hci = 0, bdaddr = 0;
    if (!data || size < 4 || (le32(data) >> 8) != size - 4) return -1;
    if (data[0] == 4) {
        if (size < 8 || data[4] != 2 || (le32(data + 4) >> 8) > size - 8)
            return -1;
        start = 8;
    } else if (data[0] != 2) return -1;
    end = start + (le32(data + start - 4) >> 8);
    /* Validate the complete tag list before modifying any bytes. */
    for (pos = start; pos < end;) {
        if (end - pos < 12) return -1;
        unsigned tag = le16(data + pos), bytes = le16(data + pos + 2);
        if (bytes > end - pos - 12 || (tag == 17 && bytes < 3) ||
            (tag == 27 && !bytes) || (tag == 2 && bytes != 6)) return -1;
        if (tag == 17) hci = 1;
        if (tag == 2) {
            bdaddr = 1;
            if (placeholder(data + pos + 12) && (!address || placeholder(address)))
                return -1;
        }
        pos += 12 + bytes;
    }
    if (!hci || !bdaddr) return -1;
    for (pos = start; pos < end; pos += 12 + le16(data + pos + 2)) {
        unsigned tag = le16(data + pos);
        if (tag == 17) { data[pos + 12] &= ~0x80u; data[pos + 13] = 0; }
        if (tag == 27) data[pos + 12] &= ~1u;
        if (tag == 2 && placeholder(data + pos + 12))
            memcpy(data + pos + 12, address, 6);
    }
    return 0;
}
