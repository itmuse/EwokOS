/* USB Mass Storage bulk-only transport for the gaokun3 boot drive.
 * Adapted from EwokOS machines/q8b/system/libs/bsp/src/bsp_usb.c. */
#include "msc.h"
#include <string.h>
#include <unistd.h>
#include <ewoksys/klog.h>
#include <ewoksys/kernel_tic.h>

#define MSC_CBW_SIGNATURE 0x43425355U
#define MSC_CSW_SIGNATURE 0x53425355U
#define MSC_MAX_SECTORS 128U
#define MSC_TIMEOUT_MS 800U
#define MSC_CACHE_PAGES 64U
#define MSC_PAGE_SECTORS 8U

typedef struct __attribute__((packed)) {
    uint32_t signature, tag, length;
    uint8_t flags, lun, command_length, command[16];
} msc_cbw_s;
typedef struct __attribute__((packed)) {
    uint32_t signature, tag, residue;
    uint8_t status;
} msc_csw_s;
typedef struct {
    xhci_dev_t *dev;
    uint8_t iface, in, out, ready;
    uint32_t tag;
    uint64_t sectors;
} msc_state_s;

static msc_state_s disk;

/* Cache small reads (MBR, inode tables, directories and PNG headers) in normal
 * RAM. Large sequential reads bypass it. The USB mutex serializes access;
 * writes invalidate overlapping pages before submission, including failures. */
static struct {
    uint64_t lba, age;
    uint8_t valid;
    uint8_t data[MSC_PAGE_SECTORS * 512U];
} read_cache[MSC_CACHE_PAGES];
static uint64_t cache_age;

static void clear_read_cache(void)
{
    for (uint32_t i = 0; i < MSC_CACHE_PAGES; i++) read_cache[i].valid = 0;
    cache_age = 0;
}

static uint32_t be32(const uint8_t *bytes)
{
    return ((uint32_t)bytes[0] << 24) | ((uint32_t)bytes[1] << 16) |
           ((uint32_t)bytes[2] << 8) | bytes[3];
}

static void put_be32(uint8_t *bytes, uint32_t value)
{
    bytes[0] = (uint8_t)(value >> 24);
    bytes[1] = (uint8_t)(value >> 16);
    bytes[2] = (uint8_t)(value >> 8);
    bytes[3] = (uint8_t)value;
}

static void reset_transport(void)
{
    usb_setup_pkt_t req = {0x21U, 0xFFU, 0, disk.iface, 0};
    if (!disk.dev || !disk.dev->used) return;
    (void)xhci_control_xfer(disk.dev, &req, NULL, false);
    req.bmRequestType = 0x02U;
    req.bRequest = 1U;
    req.wIndex = disk.in;
    (void)xhci_control_xfer(disk.dev, &req, NULL, false);
    req.wIndex = disk.out;
    (void)xhci_control_xfer(disk.dev, &req, NULL, false);
}

static int run_command(const uint8_t *cdb, uint8_t cdb_length,
                   bool input, void *buffer, uint32_t length)
{
    msc_cbw_s cbw;
    msc_csw_s csw;
    if (!disk.dev || !disk.dev->used || !xhci_port_connected(disk.dev->hc,
            disk.dev->root_port) || !cdb || cdb_length == 0 ||
        cdb_length > sizeof(cbw.command) || (length && !buffer)) return -1;
    for (unsigned attempt = 0; attempt < 2; attempt++) {
        memset(&cbw, 0, sizeof(cbw));
        cbw.signature = MSC_CBW_SIGNATURE;
        cbw.tag = ++disk.tag;
        cbw.length = length;
        cbw.flags = input ? 0x80U : 0U;
        cbw.command_length = cdb_length;
        memcpy(cbw.command, cdb, cdb_length);
        if (xhci_bulk_xfer(disk.dev, disk.out, &cbw, sizeof(cbw), false,
                MSC_TIMEOUT_MS) != sizeof(cbw)) goto recover;
        if (length && xhci_bulk_xfer(disk.dev, input ? disk.in : disk.out,
                buffer, length, input, MSC_TIMEOUT_MS) != (int)length)
            goto recover;
        if (xhci_bulk_xfer(disk.dev, disk.in, &csw, sizeof(csw), true,
                MSC_TIMEOUT_MS) != sizeof(csw)) goto recover;
        if (csw.signature != MSC_CSW_SIGNATURE || csw.tag != cbw.tag ||
            csw.residue > length) goto recover;
        return csw.status == 0U && csw.residue == 0U ? 0 : -1;
recover:
        if (!xhci_port_connected(disk.dev->hc, disk.dev->root_port)) {
            clear_read_cache();
            return -1;
        }
        reset_transport();
    }
    return -1;
}

static usbmsc_stats_t stats;

void gaokun_msc_stats(usbmsc_stats_t *out)
{
    *out = stats;
}

/* The usbhostd lock serializes all bulk requests and port changes. */
static int command(const uint8_t *cdb, uint8_t length, bool input,
                   void *buffer, uint32_t bytes)
{
    uint64_t start, end;
    bool timed = kernel_tic_nsec(&start) == 0;
    int rc = run_command(cdb, length, input, buffer, bytes);
    if (timed && kernel_tic_nsec(&end) == 0 && end >= start)
        stats.service_us += (uint32_t)((end - start) / 1000);
    stats.commands++;
    stats.bytes += bytes;
    stats.errors += rc != 0;
    stats.max_depth = 1;
    return rc;
}

static int attach(xhci_dev_t *dev, uint8_t iface, uint8_t in, uint16_t in_mps,
                  uint8_t out, uint16_t out_mps)
{
    uint8_t cdb[10] = {0};
    uint8_t inquiry[36] = {0};
    uint8_t capacity[8] = {0};
    clear_read_cache();
    disk.dev = dev;
    disk.iface = iface;
    disk.in = in;
    disk.out = out;
    disk.tag = 1U;
    if (xhci_bulk_open(dev, in, in_mps) != 0 ||
        xhci_bulk_open(dev, out, out_mps) != 0) goto fail;
    cdb[0] = 0x12U; /* INQUIRY */
    cdb[4] = sizeof(inquiry);
    if (command(cdb, 6, true, inquiry, sizeof(inquiry)) != 0) goto fail;
    memset(cdb, 0, sizeof(cdb));
    cdb[0] = 0U; /* TEST UNIT READY */
    unsigned tries;
    for (tries = 0; tries < 20; tries++) {
        if (command(cdb, 6, false, NULL, 0) == 0) break;
        usleep(100000);
    }
    if (tries == 20) goto fail;
    memset(cdb, 0, sizeof(cdb));
    cdb[0] = 0x25U; /* READ CAPACITY (10) */
    if (command(cdb, 10, true, capacity, sizeof(capacity)) != 0 ||
        be32(capacity + 4) != 512U || be32(capacity) == 0xFFFFFFFFU)
        goto fail;
    disk.sectors = (uint64_t)be32(capacity) + 1ULL;
    disk.ready = 1;
    slog("usb: disk %llu sectors\n",
             (unsigned long long)disk.sectors);
    return 0;
fail:
    slog("usb: msc probe failed\n");
    memset(&disk, 0, sizeof(disk));
    return -1;
}

int gaokun_msc_probe(xhci_dev_t *dev, const uint8_t *config, uint32_t length)
{
    uint8_t iface = 0, in = 0, out = 0, matched = 0;
    uint16_t in_mps = 0, out_mps = 0;
    if (disk.dev || !dev || !dev->used || !config) return -1;
    for (uint32_t at = 0; at + 2U <= length;) {
        uint8_t n = config[at], type = config[at + 1U];
        if (n < 2U || at + n > length) break;
        if (type == 4U && n >= 9U) {
            if (matched && in && out) break;
            matched = config[at + 5U] == 8U &&
                      (config[at + 6U] == 6U || config[at + 6U] == 4U) &&
                      config[at + 7U] == 0x50U && config[at + 3U] == 0U;
            iface = config[at + 2U];
            in = out = 0;
        } else if (type == 5U && n >= 7U && matched &&
                   (config[at + 3U] & 3U) == 2U) {
            uint16_t mps = ((uint16_t)config[at + 4U] |
                           ((uint16_t)config[at + 5U] << 8)) & 0x7FFU;
            if (!(config[at + 2U] & 0x0fU) || (config[at + 2U] & 0x70U))
                return -1;
            if (config[at + 2U] & 0x80U) { in = config[at + 2U]; in_mps = mps; }
            else { out = config[at + 2U]; out_mps = mps; }
        }
        at += n;
    }
    if (!matched || !in || !out || !in_mps || !out_mps) return -1;
    return attach(dev, iface, in, in_mps, out, out_mps) == 0 ? 0 : 1;
}

void gaokun_msc_detach(xhci_dev_t *dev)
{
    if (disk.dev == dev) {
        memset(&disk, 0, sizeof(disk));
        clear_read_cache();
    }
}

uint64_t gaokun_msc_capacity(void)
{
    return disk.ready && disk.dev && disk.dev->used ? disk.sectors : 0;
}

static uint64_t transfer(uint64_t lba, void *buffer, uint32_t sectors, bool write)
{
    uint8_t cdb[10] = {0};
    uint8_t *ptr = buffer;
    uint32_t done = 0;
    if (!ptr || !sectors || !gaokun_msc_capacity() ||
        lba > disk.sectors || sectors > disk.sectors - lba ||
        lba + sectors > 0xFFFFFFFFULL) return 0;
    cdb[0] = write ? 0x2AU : 0x28U; /* WRITE/READ (10) */
    while (done < sectors) {
        uint32_t chunk = sectors - done;
        if (chunk > MSC_MAX_SECTORS) chunk = MSC_MAX_SECTORS;
        put_be32(cdb + 2, (uint32_t)(lba + done));
        cdb[7] = (uint8_t)(chunk >> 8);
        cdb[8] = (uint8_t)chunk;
        if (command(cdb, 10, !write, ptr + (uint64_t)done * 512U,
                    chunk * 512U) != 0) break;
        done += chunk;
    }
    return done;
}

uint64_t gaokun_msc_read(uint64_t lba, void *buffer, uint32_t sectors)
{
    if (!buffer || !sectors || !gaokun_msc_capacity() ||
        lba > disk.sectors || sectors > disk.sectors - lba ||
        lba + sectors > 0xFFFFFFFFULL) return 0;
    if (!xhci_port_connected(disk.dev->hc, disk.dev->root_port)) {
        clear_read_cache();
        return 0;
    }
    if (sectors > MSC_PAGE_SECTORS) return transfer(lba, buffer, sectors, false);
    uint32_t done = 0;
    while (done < sectors) {
        uint64_t page = (lba + done) & ~(uint64_t)(MSC_PAGE_SECTORS - 1U);
        uint32_t offset = (uint32_t)(lba + done - page);
        uint32_t count = sectors - done;
        if (count > MSC_PAGE_SECTORS - offset) count = MSC_PAGE_SECTORS - offset;
        uint32_t slot = 0, victim = 0;
        for (; slot < MSC_CACHE_PAGES; slot++) {
            if (read_cache[slot].valid && read_cache[slot].lba == page) break;
            if (!read_cache[slot].valid || read_cache[slot].age < read_cache[victim].age)
                victim = slot;
        }
        if (slot == MSC_CACHE_PAGES) {
            slot = victim;
            read_cache[slot].valid = 0;
            uint32_t fill = (uint32_t)(disk.sectors - page < MSC_PAGE_SECTORS ?
                disk.sectors - page : MSC_PAGE_SECTORS);
            if (transfer(page, read_cache[slot].data, fill, false) != fill) return done;
            read_cache[slot].lba = page;
            read_cache[slot].valid = 1;
        }
        read_cache[slot].age = ++cache_age;
        memcpy((uint8_t *)buffer + (uint64_t)done * 512U,
            read_cache[slot].data + offset * 512U, count * 512U);
        done += count;
    }
    return done;
}

uint64_t gaokun_msc_write(uint64_t lba, const void *buffer, uint32_t sectors)
{
    if (sectors != 0U) {
        for (uint32_t i = 0; i < MSC_CACHE_PAGES; i++) {
            uint64_t page = read_cache[i].lba;
            if (read_cache[i].valid && page < lba + sectors &&
                (lba < page || lba - page < MSC_PAGE_SECTORS))
                read_cache[i].valid = 0;
        }
    }
    return transfer(lba, (void *)buffer, sectors, true);
}
