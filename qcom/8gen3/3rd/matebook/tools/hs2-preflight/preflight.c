/* SPDX-License-Identifier: GPL-2.0-only */
/* SC8280XP Gaokun3 preflight. No writes, no PHY/RSC/SPMI access.
 * Resource addresses are inventory, never proof of live supplies. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define DB    0x5a000000UL
#define DBSZ  0x20000u
#define BCR   0x5a032010UL
#define REF   0x5a04c04cUL
#define MP    0x5a05b000UL
#define HC    0x5a060000UL

static int board_marker(const char *buf, size_t len)
{
    static const char marker[] = "gaokun3-usb-mp-v1\n";
    return len == sizeof marker - 1 && !memcmp(buf, marker, len);
}

#ifndef PREFLIGHT_TEST
#include <ewoksys/sys.h>
#include <ewoksys/syscall.h>
#include <sysinfo.h>

static unsigned board_page(void)
{
    sys_info_t info;
    char buf[32];
    if (sys_get_sys_info(&info)) return 0;
    FILE *f = fopen("/etc/gaokun3-usb", "r");
    if (!f) return 0;
    size_t n = fread(buf, 1, sizeof buf, f);
    fclose(f);
    return board_marker(buf, n) ? info.page_size : 0;
}

static int map_region(uintptr_t va, uintptr_t pa, unsigned size)
{
    return syscall3(SYS_MEM_MAP, va, pa, size) == va;
}

static uint32_t rd(uintptr_t addr)
{
    __asm__ volatile("dmb sy" ::: "memory");
    uint32_t value = *(const volatile uint32_t *)addr;
    __asm__ volatile("dmb sy" ::: "memory");
    return value;
}
#endif

#include "../../../../system/libs/bsp/include/bsp/hs2_resources.h"
static uint32_t lookup(const char *name) { return hs2_lookup(DB, rd, name); }

static int db_mapped;
static int resources(void)
{
    static const char *names[] = {"ldod10", "ldod9", "ldoc8", "ldod2", "smpb12"};
    uint32_t addr[sizeof names / sizeof names[0]];
    int ok = 1;
    db_mapped = map_region(DB, 0x80860000UL, DBSZ);
    if (!db_mapped) return 0;
    printf("cmd-db magic=%08x", rd(DB + 4));
    for (unsigned i = 0; i < sizeof names / sizeof names[0]; i++) {
        addr[i] = lookup(names[i]);
        printf(" %s=%08x", names[i], addr[i]);
        if (!addr[i]) ok = 0;
        for (unsigned j = 0; j < i; j++)
            if (addr[i] == addr[j]) ok = 0;
    }
    printf("\n");
    return ok;
}

static int page_map(uintptr_t va, uintptr_t pa, unsigned page)
{
    uintptr_t mask = ~(uintptr_t)(page - 1);
    return map_region(va & mask, pa & mask, page);
}

static int running(uint32_t cbcr)
{
    return (cbcr & 0x80000001u) == 1;
}

/* GCC offsets per Linux gcc-sc8280xp.c. Report RCGs and voted AXI
 * branches verbatim; enabled is not a measured rate. */
static int clocks(unsigned page)
{
    if (!page_map(MP, 0x001ab000UL, page) ||
        !page_map(BCR, 0x00112010UL, page) ||
        !page_map(REF, 0x0018c04cUL, page)) return 0;
    uint32_t gdsc = rd(MP + 4), reset = rd(BCR), ref = rd(REF);
    uint32_t master = rd(MP + 0x10), sleep = rd(MP + 0x18), utmi = rd(MP + 0x1c);
    printf("gcc gdsc=%08x bcr2=%08x ref2=%08x master=%08x sleep=%08x utmi=%08x\n",
           gdsc, reset, ref, master, sleep, utmi);
    printf("gcc master_cfg=%08x utmi_cfg=%08x postdiv=%08x aggre_axi=%08x cfg_axi=%08x\n",
           rd(MP + 0x24), rd(MP + 0x3c), rd(MP + 0x50), rd(MP + 0x84), rd(MP + 0x88));
    return (gdsc & 0x80000000u) && gdsc != ~0u && !reset && running(ref) &&
           running(master) && running(sleep) && running(utmi);
}

static int idle(unsigned page)
{
    if (!page_map(HC, 0x0a400000UL, page) ||
        (page < 65536 && !page_map(HC + 0xc000, 0x0a40c000UL, page))) return 0;
    uint32_t id = rd(HC + 0xc120), gctl = rd(HC + 0xc110);
    uint32_t cfg = rd(HC + 0xc208);
    unsigned ip = id >> 16;
    printf("dwc3 id=%08x gctl=%08x phy_cfg2=%08x\n", id, gctl, cfg);
    if ((ip != 0x5533 && ip != 0x3331 && ip != 0x3332) ||
        (gctl & 0x3800) != 0x1000 || !cfg || (cfg & 0x80000040u)) return 0;
    uint32_t cap = rd(HC), hcs = rd(HC + 4);
    unsigned size = cap & 255;
    if (size < 0x20 || (size & 3) || (cap >> 16) < 0x90 ||
        (cap >> 16) == 0xffff || hcs >> 24 != 6) return 0;
    uintptr_t op = HC + size;
    uint32_t cmd = rd(op), sts = rd(op + 4);
    int ok = (cmd & 3) == 1 && !(sts & 0x1805);
    printf("hc0 cmd=%08x sts=%08x portsc", cmd, sts);
    for (unsigned i = 0; i < 6; i++) {
        uint32_t port = rd(op + 0x400 + 0x10 * i);
        printf(" %08x", port);
        if (port != 0x2a0) ok = 0;
    }
    printf("\n");
    return ok;
}

static int probe(void)
{
    unsigned page = board_page();
    if (page != 4096 && page != 16384 && page != 65536) return 1;
    int db = resources();
    if (!clocks(page)) return 2;
    if (!idle(page)) return 3;
    return db ? 0 : 4;
}

#if !defined(PREFLIGHT_TEST) && !defined(PREFLIGHT_NO_MAIN)
int main(int argc, char **argv)
{
    (void)argv;
    if (argc != 1) return 2;
    int rc = probe();
    const char *status[] = {"idle", "marker-or-page", "clocks", "controller-or-ports", "cmd-db"};
    printf("preflight=%s rail_state=unknown writes=0\n", status[rc]);
    return rc;
}
#endif
