/* SPDX-License-Identifier: GPL-2.0-only */
/* GENI UART2 (QUP0 SE2), GPIO121/122/123/124 CTS/RTS/TX/RX.
 * FIFO programming follows EwokOS uartd and Linux qcom_geni_serial.c.
 * Unlike the console, Bluetooth requires hardware CTS/RTS flow control. */
#include "geni_uart.h"
#include "platform.h"
#include <ewoksys/syscall.h>

#define UART 0x58000000ULL
#define GCC  0x58100000ULL
#define TLMM 0x58400000ULL
#define QUP  0x58800000ULL
#define ROOT 0x173a8U
static unsigned tx_depth, rx_depth;
static uint32_t rx_word;
static unsigned rx_bytes;
static int mapped;
static int uart_accessible, error_logged;

static uint32_t rd(uintptr_t base, unsigned off)
{
    uint32_t value = *(volatile uint32_t *)(base + off);
    __asm__ volatile("dmb oshld" ::: "memory");
    return value;
}
static void wr(uintptr_t base, unsigned off, uint32_t value)
{
    __asm__ volatile("dmb oshst" ::: "memory");
    *(volatile uint32_t *)(base + off) = value;
    __asm__ volatile("dsb sy" ::: "memory");
}

void gaokun_bt_uart_diagnose(const char *reason)
{
    if (!uart_accessible || error_logged) return;
    error_logged = 1;
    slog("gaokun-bt: UART2 %s status=%x m_irq=%x s_irq=%x tx_fifo=%x rx_fifo=%x ios=%x\n",
            reason, rd(UART, 0x40), rd(UART, 0x610), rd(UART, 0x640),
            rd(UART, 0x800), rd(UART, 0x804), rd(UART, 0x908));
}
static int map(uintptr_t va, uintptr_t pa, unsigned size)
{
    return syscall3(SYS_MEM_MAP, va, pa, size) == va ? 0 : -1;
}
static int wait_clear(uintptr_t base, unsigned off, uint32_t mask)
{
    uint64_t end = now_ns() + 100ULL * NSEC_PER_MSEC;
    do {
        if (!(rd(base, off) & mask)) return 0;
        usleep((100000) / 1000);
    } while (now_ns() < end);
    return -1;
}

void gaokun_bt_reset(int enabled)
{
    if (!mapped) return;
    /* Latch before enabling output. Never cycle the combo's supply here. */
    unsigned pin = 0x85000; /* TLMM GPIO133 */
    uint32_t value = rd(TLMM, pin + 4);
    wr(TLMM, pin + 4, enabled ? value | 2u : value & ~2u);
    value = rd(TLMM, pin);
    wr(TLMM, pin, (value & ~0x3ffu) | (7u << 6) | (1u << 9));
}

int gaokun_bt_address(uint8_t address[6])
{
    /* Same SC8280XP device-serial row as WLAN's identity fallback. The
     * shipped NVM has a placeholder BD_ADDR, shared by every tablet. */
    const uintptr_t fuse = 0x58900000ULL;
    if (map(fuse, 0x00784000, 0x4000)) return -1;
    uint32_t serial = rd(fuse, 0x2134), oem = rd(fuse, 0x2138);
    if (!serial || serial == UINT32_MAX) return -1;
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned i = 0; i < 8; i++) {
        hash ^= (i < 4 ? serial : oem) >> ((i & 3) * 8) & 255;
        hash *= 1099511628211ULL;
    }
    /* Little-endian HCI address, locally administered prefix 02. */
    for (unsigned i = 0; i < 5; i++) address[i] = hash >> (8 * i);
    address[5] = 2;
    return 0;
}

static uint64_t root_rate(unsigned cfg, unsigned m, unsigned nreg)
{
    unsigned parent = (cfg >> 8) & 7;
    uint64_t rate = parent == 0 ? 19200000 : parent == 1 ? 600000000 :
                    parent == 6 ? 300000000 : 0;
    rate = rate * 2 / ((cfg & 31) + 1);
    if (cfg & 0x3000) {
        unsigned n = ((~nreg) & 0xffff) + m;
        rate = n ? rate * m / n : 0;
    }
    return rate;
}

static int clock_setup(void)
{
    unsigned sampling = rd(QUP, 4) >= 0x20050000 ? 16 : 32;
    uint64_t target = 115200u * sampling;
    uint64_t rate = 0;
    unsigned index = 0;
    /* Firmware-owned DFS tables are immutable: choose an exact rate and
     * tell the SE which level to use, rather than rewriting another SE. */
    if (rd(GCC, ROOT + 0x14) & 1) {
        for (index = 0; index < 8; index++) {
            rate = root_rate(rd(GCC, ROOT + 0x1c + index * 4),
                    rd(GCC, ROOT + 0x5c + index * 4) & 0xffff,
                    rd(GCC, ROOT + 0x9c + index * 4));
            if (rate >= target && rate % target == 0 && rate / target <= 4095)
                break;
        }
        if (index == 8) return -1;
    } else {
        /* gcc-sc8280xp.c: 7.3728 MHz = GPLL0-even * 384/15625.
         * Preserve the PLL configuration, vote only its existing output. */
        wr(GCC, 0x52028, rd(GCC, 0x52028) | 1u);
        wr(GCC, ROOT + 8, 384);
        wr(GCC, ROOT + 12, (~(15625u - 384u)) & 0xffff);
        wr(GCC, ROOT + 16, (~15625u) & 0xffff);
        unsigned cfg = rd(GCC, ROOT + 4);
        wr(GCC, ROOT + 4, (cfg & ~0x373fu) | 0x2601);
        wr(GCC, ROOT, rd(GCC, ROOT) | 1u);
        if (wait_clear(GCC, ROOT, 1)) return -1;
        rate = 7372800;
    }
    wr(UART, 0x7c, index);
    wr(UART, 0x48, 1u | ((unsigned)(rate / target) << 4));
    wr(UART, 0x4c, 1u | ((unsigned)(rate / target) << 4));
    slog("gaokun-bt: UART2 115200 8N1 RTS/CTS source=%u divider=%u DFS=%u\n",
            (unsigned)rate, (unsigned)(rate / target), index);
    return 0;
}

int gaokun_bt_uart_open(void)
{
    static const unsigned gates[] = {0x17004, 0x17008, 0x1700c, 0x17014, 0x173a4};
    error_logged = uart_accessible = 0;
    if (!mapped) {
        if (map(UART, 0x00988000, 0x4000) || map(GCC, 0x00100000, 0x100000) ||
            map(TLMM, 0x0f100000, 0x100000) || map(QUP, 0x009c0000, 0x4000))
            return -1;
        mapped = 1;
    }
    /* pcie.drv has completed its power sequence before the caller enters. */
    wr(GCC, 0x52008, rd(GCC, 0x52008) | 0x13c0u);
    for (unsigned i = 0; i < sizeof(gates) / sizeof(gates[0]); i++) {
        if (wait_clear(GCC, gates[i], 1u << 31)) {
            slog("gaokun-bt: UART2 clock gate off GCC+%x=%x\n", gates[i], rd(GCC, gates[i]));
            return -1;
        }
    }
    uart_accessible = 1;
    if (((rd(UART, 0x68) >> 8) & 255) != 2) {
        slog("gaokun-bt: UART2 has no UART SE firmware\n");
        return -1;
    }
    gaokun_bt_reset(0);
    for (unsigned pin = 121; pin <= 124; pin++) {
        unsigned off = pin * 0x1000;
        unsigned bias = pin == 121 ? 2 : pin == 124 ? 3 : 0;
        wr(TLMM, off, (rd(TLMM, off) & ~0x3ffu) | 4u | bias);
    }
    if (rd(UART, 0x40) & 1) wr(UART, 0x604, 2);
    if (rd(UART, 0x40) & 0x1000) wr(UART, 0x634, 2);
    if (wait_clear(UART, 0x40, 0x1001)) {
        gaokun_bt_uart_diagnose("sequencer abort timeout");
        return -1;
    }
    tx_depth = (rd(UART, 0xe24) >> 16) & 0x3f;
    rx_depth = (rd(UART, 0xe28) >> 16) & 0x3f;
    if (tx_depth < 4 || rx_depth < 4) {
        gaokun_bt_uart_diagnose("invalid FIFO geometry");
        return -1;
    }
    wr(UART, 0x28, rd(UART, 0x28) | 0x7f);
    wr(UART, 0xe30, rd(UART, 0xe30) | 15);
    wr(UART, 0x24, 0x7f); wr(UART, 0x20, 1);
    wr(UART, 0xe18, 0); wr(UART, 0xe1c, 0xffffffff);
    wr(UART, 0x258, 0); wr(UART, 0x254, 0);
    wr(UART, 0x614, 0x33c0007f); wr(UART, 0x644, 0x03003e3f);
    wr(UART, 0x618, 0xffffffff); wr(UART, 0x648, 0xffffffff);
    wr(UART, 0xc44, 0xffffffff); wr(UART, 0xd44, 0xffffffff);
    wr(UART, 0x260, 0x4380e); wr(UART, 0x264, 0xc3e0e);
    wr(UART, 0x284, 0x4380e); wr(UART, 0x288, 0xc3e0e);
    wr(UART, 0x25c, 0); /* CTS honored */
    wr(UART, 0x280, 0); wr(UART, 0x2a4, 0); wr(UART, 0x2a8, 0);
    wr(UART, 0x268, 8); wr(UART, 0x28c, 8); wr(UART, 0x26c, 0);
    wr(UART, 0x22c, 0); wr(UART, 0x294, 160); wr(UART, 0x2ac, 0);
    wr(UART, 0x80c, 2); wr(UART, 0x810, 1); wr(UART, 0x814, rx_depth - 2);
    if (clock_setup()) {
        gaokun_bt_uart_diagnose("clock source setup failed");
        return -1;
    }
    for (unsigned i = 0; i < rx_depth && (rd(UART, 0x804) & 0x1ffffff); i++)
        (void)rd(UART, 0x780);
    rx_bytes = 0;
    wr(UART, 0x630, 1u << 27);
    usleep((100ULL * NSEC_PER_MSEC) / 1000);
    gaokun_bt_reset(1);
    usleep((150ULL * NSEC_PER_MSEC) / 1000);
    return 0;
}

int gaokun_bt_uart_byte(uint8_t *byte)
{
    unsigned irq = rd(UART, 0x640);
    /* Overrun/parity/framing errors invalidate the H4 session. */
    if (irq & ((3u << 24) | (3u << 9) | (3u << 11))) {
        gaokun_bt_uart_diagnose("RX error");
        return -1;
    }
    if (irq) wr(UART, 0x648, irq);
    if (!rx_bytes) {
        unsigned status = rd(UART, 0x804), words = status & 0x1ffffff;
        if (!words) return 0;
        if (words > rx_depth) {
            gaokun_bt_uart_diagnose("RX FIFO count invalid");
            return -1;
        }
        rx_bytes = words == 1 && (status & (1u << 31)) ? (status >> 28) & 7 : 4;
        if (!rx_bytes) rx_bytes = 4;
        if (rx_bytes > 4) {
            gaokun_bt_uart_diagnose("RX last-byte count invalid");
            return -1;
        }
        rx_word = rd(UART, 0x780);
    }
    *byte = (uint8_t)rx_word;
    rx_word >>= 8; rx_bytes--;
    return 1;
}

int gaokun_bt_uart_write(const uint8_t *data, unsigned length)
{
    unsigned sent = 0;
    uint64_t end = now_ns() + NSEC_PER_SEC;
    if (!data || !length || length > 1029) return -1;
    wr(UART, 0x618, 0xffffffff);
    wr(UART, 0x270, length); wr(UART, 0x600, 1u << 27);
    do {
        unsigned irq = rd(UART, 0x610);
        if (irq & ((7u << 1) | (3u << 28))) break;
        unsigned words = rd(UART, 0x800) & 0xfffffff;
        while (words < tx_depth - 1 && sent < length) {
            uint32_t word = 0;
            for (unsigned i = 0; i < 4 && sent < length; i++)
                word |= (uint32_t)data[sent++] << (i * 8);
            wr(UART, 0x700, word); words++;
        }
        if (irq & 1) {
            wr(UART, 0x618, irq);
            return sent == length ? 0 : -1;
        }
        if (irq & (1u << 30)) wr(UART, 0x618, 1u << 30);
        usleep((100000) / 1000);
    } while (now_ns() < end);
    wr(UART, 0x604, 2);
    (void)wait_clear(UART, 0x40, 1);
    slog("gaokun-bt: UART2 TX failed sent=%u/%u irq=%x\n", sent, length, rd(UART, 0x610));
    return -1;
}
