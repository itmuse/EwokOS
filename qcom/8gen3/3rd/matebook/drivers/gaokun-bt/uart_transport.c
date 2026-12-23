/* SPDX-License-Identifier: GPL-2.0-only */
#include "geni_uart.h"
#include "qca_uart_protocol.h"
#ifndef GK_BT_HOST_TEST
#include "platform.h"
#include <bt/bsp_bt.h>
#include <bsp/pcie.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define QUEUE_SIZE 16
static qca_h4_s rx;
static uint8_t events[QUEUE_SIZE][257];
static unsigned sizes[QUEUE_SIZE], head, count;
static int ready, awake = 1, failed;
/* A synchronous TX wake can receive HCI traffic before its ACK. Keep
 * btd's byte stream in order, including any partially received packet. */
static uint8_t stream[16384];
static unsigned first, pending;
static uint64_t last_rx;
static const char *stage;

/* Only bootstrap metadata and failed command responses; never stream HCI
 * discovery/device payloads or the hundreds of successful TLV acknowledgments. */
static void log_bootstrap_event(const uint8_t *event, unsigned length)
{
    static const char hex[] = "0123456789abcdef";
    char text[65];
    unsigned bytes = length < 32 ? length : 32;
    for (unsigned i = 0; i < bytes; i++) {
        text[2 * i] = hex[event[i] >> 4];
        text[2 * i + 1] = hex[event[i] & 15];
    }
    text[2 * bytes] = 0;
    slog("gaokun-bt: bootstrap %s response bytes=%u data=%s\n", stage, length, text);
}

static int pump(int stop_at_event)
{
    uint8_t byte;
    for (unsigned budget = 0; budget < 1024; budget++) {
        int result = gaokun_bt_uart_byte(&byte);
        if (result < 0) { failed = 1; return -1; }
        if (!result) break;
        last_rx = now_ns();
        /* Only packet boundaries can contain IBS. Feed SCO/ISO as well
         * to skip their entire payloads: btd understands only ACL/events. */
        unsigned type = rx.type ? rx.type : byte;
        result = qca_h4_feed(&rx, byte);
        if (ready && (type == 2 || type == 4)) {
            if (pending == sizeof(stream)) {
                slog("gaokun-bt: runtime H4 queue overflow\n");
                return -1;
            }
            stream[(first + pending++) % sizeof(stream)] = byte;
            continue;
        }
        if (result == 2) {
            byte = 0xfc; /* IBS_WAKE_ACK, never H4-framed */
            if (gaokun_bt_uart_write(&byte, 1)) { failed = 1; return -1; }
        } else if (result == 3) awake = 0;
        else if (result == 4) awake = 1;
        else if (result == 1) {
            if (count == QUEUE_SIZE) {
                slog("gaokun-bt: HCI event queue overflow\n");
                failed = 1; return -1;
            }
            unsigned slot = (head + count++) % QUEUE_SIZE;
            sizes[slot] = rx.used;
            memcpy(events[slot], rx.event, rx.used);
            /* Leave any bytes after the final bootstrap Reset for btd. */
            if (stop_at_event) break;
        }
    }
    if (rx.type && now_ns() - last_rx > NSEC_PER_SEC) {
        /* A truncated packet cannot silently consume subsequent HCI traffic. */
        slog("gaokun-bt: incomplete H4 type=%u header=%u/%u remaining=%u\n",
                rx.type, rx.header_used, rx.header_size, rx.remaining);
        failed = 1;
        return -1;
    }
    return 0;
}

static int read_event(uint8_t *event, unsigned capacity)
{
    if (!count && pump(1)) return -1;
    if (!count) return 0;
    unsigned size = sizes[head];
    if (size > capacity) return -1;
    memcpy(event, events[head], size);
    head = (head + 1) % QUEUE_SIZE; count--;
    return (int)size;
}

static int ensure_awake(void)
{
    if (pump(0)) return -1;
    if (!awake) {
        uint64_t end = now_ns() + 2ULL * NSEC_PER_SEC;
        uint64_t next_wake = 0;
        while (!awake && now_ns() < end) {
            if (now_ns() >= next_wake) {
                const uint8_t wake = 0xfd;
                if (gaokun_bt_uart_write(&wake, 1)) return -1;
                next_wake = now_ns() + 100ULL * NSEC_PER_MSEC;
            }
            if (pump(0)) return -1;
            if (!awake) usleep((NSEC_PER_MSEC) / 1000);
        }
        if (!awake) return -1;
    }
    return 0;
}

static int send_command(const uint8_t *command, unsigned length)
{
    uint8_t packet[259];
    if (!command || length < 3 || length > 258 || length != command[2] + 3u)
        return -1;
    if (ensure_awake()) return -1;
    packet[0] = 1;
    memcpy(packet + 1, command, length);
    return gaokun_bt_uart_write(packet, length + 1);
}

static int command(uint16_t opcode, const uint8_t *params, unsigned length,
                   uint8_t event[257])
{
    uint8_t packet[258];
    uint64_t end = now_ns() + 3ULL * NSEC_PER_SEC;
    if (length > 255) return -1;
    packet[0] = (uint8_t)opcode; packet[1] = opcode >> 8; packet[2] = length;
    if (length) memcpy(packet + 3, params, length);
    if (send_command(packet, length + 3)) {
        slog("gaokun-bt: bootstrap command TX failed stage=%s op=%x\n", stage, opcode);
        gaokun_bt_uart_diagnose("bootstrap TX failure");
        return -1;
    }
    while (now_ns() < end) {
        int bytes = read_event(event, 257);
        if (bytes < 0) {
            slog("gaokun-bt: bootstrap command RX failed stage=%s op=%x\n", stage, opcode);
            gaokun_bt_uart_diagnose("bootstrap RX failure");
            return -1;
        }
        if (bytes >= 6 && event[0] == 0x0e &&
            event[3] == (uint8_t)opcode && event[4] == opcode >> 8)
        {
            if (event[5]) {
                log_bootstrap_event(event, bytes);
                return -1;
            }
            return bytes;
        }
        if (bytes >= 6 && event[0] == 0x0f && event[2] &&
            event[4] == (uint8_t)opcode && event[5] == opcode >> 8) {
            log_bootstrap_event(event, bytes);
            return -1;
        }
        if (!bytes) usleep((NSEC_PER_MSEC) / 1000);
    }
    slog("gaokun-bt: bootstrap command timeout stage=%s op=%x\n", stage, opcode);
    gaokun_bt_uart_diagnose("bootstrap timeout");
    return -1;
}

static uint8_t *firmware(const char *name, unsigned *size)
{
    char path[128];
    snprintf(path, sizeof(path), "/etc/firmware/qca/%s", name);
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    long bytes = fseek(fp, 0, SEEK_END) ? -1 : ftell(fp);
    if (bytes < 4 || bytes > 2 * 1024 * 1024 || fseek(fp, 0, SEEK_SET)) {
        fclose(fp);
        return NULL;
    }
    uint8_t *data = malloc(bytes);
    if (data && fread(data, 1, bytes, fp) != (size_t)bytes) {
        free(data);
        data = NULL;
    }
    fclose(fp);
    if (!data) return NULL;
    *size = (unsigned)bytes;
    slog("gaokun-bt: firmware %s bytes=%u\n", name, *size);
    return data;
}

static int download(uint8_t *data, unsigned size, unsigned mode)
{
    uint8_t packet[248], event[257];
    for (unsigned pos = 0; pos < size;) {
        unsigned bytes = size - pos;
        if (bytes > 243) bytes = 243;
        packet[0] = 0; packet[1] = 0xfc; packet[2] = bytes + 2;
        packet[3] = 0x1e; packet[4] = bytes;
        memcpy(packet + 5, data + pos, bytes);
        int last = pos + bytes == size;
        /* WCN6855 uses Command Complete rather than Rome's vendor event.
         * Modes 1/3 skip intermediate acknowledgements; final always ACKs. */
        if ((mode == 1 || mode == 3) && !last) {
            if (send_command(packet, bytes + 5)) return -1;
        } else {
            int got = command(0xfc00, packet + 3, bytes + 2, event);
            if (got != 7 || event[6] != 0x1e) return -1;
        }
        pos += bytes;
    }
    return 0;
}

static int setup(void)
{
    uint8_t event[257], subcommand;
    qca_uart_version_s version;
    char patch[32], nvm[32];
    unsigned bytes, mode;
    uint8_t *data;
    stage = "UART2/clock/pinmux";
    if (gaokun_bt_uart_open()) return -1;
    memset(&rx, 0, sizeof(rx)); head = count = failed = 0; awake = 1;
    first = pending = 0;
    stage = "ROM version";
    subcommand = 0x19;
    int got = command(0xfc00, &subcommand, 1, event);
    if (got < 0) return -1;
    log_bootstrap_event(event, got);
    if (qca_uart_version(event, got, &version)) {
        slog("gaokun-bt: malformed WCN6855 ROM version response\n");
        return -1;
    }
    slog("gaokun-bt: WCN6855 product=%x soc=%x ROM=%x patch=%x\n",
            version.product, version.soc, version.rom, version.patch);
    stage = "ROM firmware selection";
    if (qca_uart_names(&version, 0, patch, nvm)) {
        slog("gaokun-bt: no packaged UART firmware for this product/ROM\n");
        return -1;
    }
    stage = "UART rampatch";
    data = firmware(patch, &bytes);
    if (!data) return -1;
    int rc = qca_uart_patch(data, bytes, &version, &mode);
    if (!rc) rc = download(data, bytes, mode);
    free(data);
    if (rc) return -1;
    usleep((10ULL * NSEC_PER_MSEC) / 1000);
    stage = "board ID";
    subcommand = 0x23;
    got = command(0xfc00, &subcommand, 1, event);
    if (got < 10 || event[6] != subcommand) return -1;
    uint16_t board = ((uint16_t)event[8] << 8) | event[9];
    if (qca_uart_names(&version, board, patch, nvm)) return -1;
    slog("gaokun-bt: board=%x NVM=%s\n", board, nvm);
    stage = "UART NVM";
    data = firmware(nvm, &bytes);
    if (!data && board && board != 0xffff) {
        if (qca_uart_names(&version, 0, patch, nvm)) return -1;
        data = firmware(nvm, &bytes); /* Linux btqca's generic fallback */
    }
    if (!data) return -1;
    uint8_t address[6];
    const uint8_t *identity = gaokun_bt_address(address) ? 0 : address;
    rc = qca_uart_nvm(data, bytes, identity);
    if (!rc) rc = download(data, bytes, 0);
    free(data);
    if (rc) return -1;
    stage = "disable logging";
    const uint8_t logging[2] = {0x14, 0};
    if (command(0xfc17, logging, sizeof(logging), event) < 0) return -1;
    stage = "HCI reset";
    if (command(0x0c03, 0, 0, event) < 0) return -1;
    slog("gaokun-bt: WCN6855 UART firmware operational\n");
    return 0;
}

/* pcied publishes the snapshot after sequencing the common radio rail.
 * NVM requests no IBS, but the controller may still send sleep tokens. */
int bsp_bt_init(bool recovery)
{
    (void)recovery;
    ready = 0;
    stage = "waiting for pcied";
    if (qcom8gen3_pcie_service_get_count() < 0) return -1;
    if (setup()) {
        slog("gaokun-bt: setup failed at %s\n", stage);
        gaokun_bt_reset(0);
        return -1;
    }
    ready = 1;
    stage = "ready";
    return 0;
}

void bsp_bt_power_off(void)
{
    ready = 0;
    gaokun_bt_reset(0);
    stage = "off";
}

int bsp_bt_send(uint8_t type, const uint8_t *data, size_t length)
{
    uint8_t packet[1029];
    if (!ready || !data || !length || length >= sizeof(packet)) return -1;
    packet[0] = type;
    memcpy(packet + 1, data, length);
    if (!ensure_awake() && !gaokun_bt_uart_write(packet, length + 1)) return 0;
    ready = 0;
    stage = "TX error";
    return -1;
}

int bsp_bt_recv(uint32_t timeout_ms)
{
    uint64_t end = timeout_ms ? now_ns() + timeout_ms * NSEC_PER_MSEC : 0;
    do {
        if (!ready) {
            if (timeout_ms) usleep(500);
            return -1;
        }
        if (!pending && pump(0)) {
            ready = 0;
            stage = "RX error";
            return -1;
        }
        if (pending) {
            int byte = stream[first];
            first = (first + 1) % sizeof(stream);
            pending--;
            return byte;
        }
        if (!timeout_ms) break;
        /* EwokOS spins for usleep <= 200 us. Park between FIFO polls. */
        usleep(500);
    } while (now_ns() < end);
    return -1;
}

int bsp_bt_wait_readable(uint32_t timeout_ms)
{
    (void)timeout_ms;
    return -1;
}

int bsp_bt_flush(void)
{
    int n = 0;
    while (n < 4096 && bsp_bt_recv(0) >= 0) n++;
    return n;
}

void bsp_bt_firmware(const uint8_t **data, uint32_t *len)
{
    *data = NULL;
    *len = 0;
}

void bsp_bt_diag_str(char *buf, size_t size)
{
    snprintf(buf, size, "uart2=%s", stage ? stage : "idle");
}
