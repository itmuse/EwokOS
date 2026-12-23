/* Exercise the port against an in-memory BOT target, without any USB access. */
#include "msc.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static uint8_t media[19 * 512], cbw[31];
static bool online = true, fail_write;
static int reads, writes;
static xhci_dev_t disk = { .used = true, .root_port = 1 };

bool xhci_port_connected(xhci_hc_t *hc, int port) {
    assert(!hc && port == 1);
    return online;
}

int xhci_control_xfer(xhci_dev_t *dev, const usb_setup_pkt_t *req, void *data, bool input) {
    assert(dev == &disk && req && !data && !input);
    return 0;
}

int xhci_bulk_open(xhci_dev_t *dev, uint8_t ep, uint16_t mps) {
    assert(dev == &disk && (ep == 0x81 || ep == 2) && mps == 512);
    return 0;
}

int xhci_bulk_xfer(xhci_dev_t *dev, uint8_t ep, void *buf,
                   uint32_t len, bool input, uint32_t timeout) {
    uint8_t *p = buf;
    assert(dev == &disk && ep == (input ? 0x81 : 2) && timeout > 0);
    if (!input && len == sizeof(cbw)) {
        assert(!memcmp(p, "USBC", 4));
        memcpy(cbw, p, len);
    } else if (input && len == 13) {
        memset(p, 0, len);
        memcpy(p, "USBS", 4);
        memcpy(p + 4, cbw + 4, 4);
        if (fail_write && cbw[15] == 0x2a) p[12] = 1;
    } else if (cbw[15] == 0x25) {
        assert(input && len == 8);
        memset(p, 0, len);
        p[3] = 18;
        p[6] = 2;
    } else if (cbw[15] == 0x12) {
        assert(input && len == 36);
        memset(p, 0, len);
    } else {
        unsigned offset = cbw[20] * 512;
        assert(cbw[15] == (input ? 0x28 : 0x2a));
        assert(cbw[23] * 512u == len && offset + len <= sizeof(media));
        if (input) {
            ++reads;
            memcpy(buf, media + offset, len);
        } else {
            ++writes;
            memcpy(media + offset, buf, len);
        }
    }
    return (int)len;
}

int main(void) {
    uint8_t cfg[] = {9,4,0,0,2,8,6,0x50,0, 7,5,0x81,2,0,2,0, 7,5,2,2,0,2,0};
    uint8_t buf[1024] = {0};
    assert(gaokun_msc_probe(&disk, cfg, sizeof(cfg)-1) == -1);
    assert(!gaokun_msc_probe(&disk, cfg, sizeof(cfg)));
    assert(gaokun_msc_capacity() == 19);
    assert(gaokun_msc_read(7, buf, 2) == 2 && reads == 2);
    assert(gaokun_msc_read(8, buf, 1) == 1 && reads == 2);
    buf[0] = 42;
    assert(gaokun_msc_write(8, buf, 1) == 1 && writes == 1);
    buf[0] = 0;
    assert(gaokun_msc_read(8, buf, 1) == 1 && reads == 3 && buf[0] == 42);
    fail_write = true;
    buf[0] = 13;
    assert(!gaokun_msc_write(8, buf, 1));
    assert(gaokun_msc_read(8, buf, 1) == 1 && reads == 4 && buf[0] == 13);
    assert(!gaokun_msc_read(18, buf, 2));
    assert(!gaokun_msc_write(UINT64_MAX, buf, 1));
    assert(gaokun_msc_read(18, buf, 1) == 1 && reads == 5);
    online = false;
    assert(!gaokun_msc_read(18, buf, 1));
    gaokun_msc_detach(&disk);
    assert(!gaokun_msc_capacity());
    usbmsc_stats_t stats;
    gaokun_msc_stats(&stats);
    assert(stats.commands == 10 && stats.errors == 1 && stats.service_us == 10);
    puts("Gaokun3 USB MSC tests passed");
    return 0;
}
