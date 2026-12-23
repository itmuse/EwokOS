/* SPDX-License-Identifier: GPL-2.0-only */
/* Replay the actual BSP hooks against a scripted UART and virtual clock. */
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#define GK_BT_HOST_TEST
#define NSEC_PER_SEC 1000000000ULL
#define NSEC_PER_MSEC 1000000ULL
#define slog(...) ((void)0)
static uint64_t clock_ns;
static uint64_t now_ns(void) { return clock_ns; }
static void usleep(unsigned us) { assert(us > 200); clock_ns += us * 1000ULL; }
static int qcom8gen3_pcie_service_get_count(void) { return -1; }
#include "uart_transport.c"

static uint8_t input[4096], output[4096];
static unsigned pos, length, written, ack_after, wakes;
static void inject(const uint8_t *p, unsigned n)
{
    assert(length + n <= sizeof(input));
    memcpy(input + length, p, n);
    length += n;
}
int gaokun_bt_uart_byte(uint8_t *out)
{
    if (pos == length) return 0;
    *out = input[pos++];
    return 1;
}
int gaokun_bt_uart_write(const uint8_t *p, unsigned n)
{
    assert(written + n <= sizeof(output));
    memcpy(output + written, p, n);
    written += n;
    if (n == 1 && p[0] == 0xfd && ++wakes == ack_after) {
        /* Crossed wake, an ACL and an event before the actual wake ACK. */
        const uint8_t reply[] = {0xfd, 2,0xfc,0xfd,3,0,0xfc,0xfd,0xfe, 4,0xfe,0, 0xfc};
        inject(reply, sizeof(reply));
    }
    return 0;
}
void gaokun_bt_uart_diagnose(const char *reason) { (void)reason; }
void gaokun_bt_reset(int on) { (void)on; }
int gaokun_bt_address(uint8_t addr[6]) { (void)addr; return -1; }
int gaokun_bt_uart_open(void) { return -1; }

int main(void)
{
    const uint8_t boot[] = {4,0x0e,4,1,3,12,0, 0xfd,4,0xfc,3,0xfe,0xfd,0xfc};
    uint8_t event[257];
    inject(boot, sizeof(boot));
    assert(read_event(event, sizeof(event)) == 6);
    assert(!memcmp(event, boot + 1, 6) && written == 0);
    ready = 1;
    for (unsigned i = 8; i < sizeof(boot); i++) assert(bsp_bt_recv(0) == boot[i]);
    assert(written == 1 && output[0] == 0xfc);
    assert(bsp_bt_recv(0) < 0 && clock_ns == 0);
    assert(bsp_bt_recv(1) < 0 && clock_ns == NSEC_PER_MSEC);

    const uint8_t skip[] = {3,1,2,2,0xfd,0xfe, 5,1,2,1,0xc0,0xfd, 0xfe};
    const uint8_t cmd[] = {3,12,0};
    inject(skip, sizeof(skip));
    first = sizeof(stream) - 2;
    ack_after = 2;
    assert(!bsp_bt_send(1, cmd, sizeof(cmd)));
    const uint8_t tx[] = {0xfc,0xfd,0xfd,0xfc,1,3,12,0};
    assert(written == sizeof(tx) && !memcmp(tx, output, written));
    const uint8_t data[] = {2,0xfc,0xfd,3,0,0xfc,0xfd,0xfe, 4,0xfe,0};
    for (unsigned i = 0; i < sizeof(data); i++) assert(bsp_bt_recv(0) == data[i]);
    assert(bsp_bt_recv(0) < 0);
    assert(!bsp_bt_send(2, data + 1, 7));
    assert(written == sizeof(tx) + 8 && !memcmp(output + sizeof(tx), data, 8));

    /* A fragmented ACL payload must not be interpreted as sleep or wake. */
    inject(data, 5);
    for (unsigned i = 0; i < 5; i++) assert(bsp_bt_recv(0) == data[i]);
    inject(data + 5, 3);
    assert(bsp_bt_flush() == 3 && awake && written == sizeof(tx) + 8);

    /* Without a wake ACK no HCI packet may escape. */
    inject(skip + sizeof(skip) - 1, 1);
    unsigned before = written;
    uint64_t start = now_ns();
    assert(bsp_bt_send(1, cmd, sizeof(cmd)) < 0 && !ready);
    assert(now_ns() - start == 2 * NSEC_PER_SEC && written - before == 20);
    for (unsigned i = before; i < written; i++) assert(output[i] == 0xfd);
    return 0;
}
