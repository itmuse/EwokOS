/* SPDX-License-Identifier: GPL-2.0-only */
#include <assert.h>
#include <stdint.h>
#include <string.h>
static unsigned page, maps, fail_map;
static unsigned board_page(void) { return page; }
static uint32_t rd(uintptr_t addr);
static int map_region(uintptr_t va, uintptr_t pa, unsigned size);
#define PREFLIGHT_TEST
#include "smps.c"

static uint32_t db[DBSZ / 4], hc[65536 / 4], mp[256 / 4], bcr, ref;
#define OP 0x20
#define PORT(n) hc[(OP + 0x400 + 0x10 * (n)) / 4]
static int map_region(uintptr_t va, uintptr_t pa, unsigned size)
{
#ifdef INIT_TEST
    if (va == (0x5a079000UL & ~(uintptr_t)(page - 1))) {
        assert(pa == (0x088e9000UL & ~(uintptr_t)(page - 1)) && size == page);
        return ++maps != fail_map;
    }
#endif
    uintptr_t mask = ~(uintptr_t)(page - 1);
    const uintptr_t va_list[] = {DB, MP, BCR, REF, HC, HC + 0xc000};
    const uintptr_t pa_list[] = {0x80860000, 0x1ab000, 0x112010, 0x18c04c, 0xa400000, 0xa40c000};
    assert(maps < 6 && va == (va_list[maps] & mask) && pa == (pa_list[maps] & mask));
    assert(size == (maps ? page : DBSZ));
    return ++maps != fail_map;
}
#ifdef INIT_TEST
static uint32_t read_phy(uintptr_t addr);
#endif
static uint32_t rd(uintptr_t addr)
{
#ifdef INIT_TEST
    if (addr >= 0x5a070000UL) return read_phy(addr);
#endif
    assert(!(addr & 3));
    if (addr >= DB && addr < DB + DBSZ) return db[(addr - DB)/4];
    if (addr >= MP && addr < MP + sizeof mp) return mp[(addr - MP)/4];
    if (addr == BCR) return bcr;
    if (addr == REF) return ref;
    assert(addr >= HC && addr < HC + sizeof hc && maps >= 5);
    return hc[(addr - HC)/4];
}

static void setup(void)
{
    maps = fail_map = bcr = 0;
    ref = 1;
    memset(db, 0, sizeof db);
    db[1] = 0x0c0330db;
    db[2] = 4;
    db[3] = 5 << 16;
    const char *names[] = {"ldod10","ldod9","ldoc8","ldod2","smpb12"};
    for (int i = 0; i < 5; i++) {
        memcpy(db + 36 + i * 6, names[i], strlen(names[i]));
        db[40 + i * 6] = 0x40200 + i * 16;
    }
    mp[1] = 0xf822f000;
    mp[4] = 0x221;
    mp[6] = mp[7] = 1;
    hc[0xc120/4] = 0x33310000;
    hc[0xc110/4] = 0x1000;
    hc[0xc208/4] = 0x100;
    hc[0] = 0x01000000 + OP;
    hc[1] = 6u << 24;
    hc[OP/4] = 1;
    hc[OP/4+1] = 0;
    for (int i = 0; i < 6; i++) PORT(i) = 0x2a0;
}
#ifndef INIT_TEST
int main(void)
{
    char marker[] = "gaokun3-usb-mp-v1\n";
    assert(board_marker(marker, sizeof marker - 1));
    assert(!board_marker(marker, sizeof marker));
    marker[3] = 'x';
    assert(!board_marker(marker, sizeof marker - 1));
    assert(probe() == 1 && maps == 0);
    for (page = 4096; page <= 65536; page *= 4) {
        setup();
        assert(!probe() && maps == (page == 65536 ? 5 : 6));
    }
    page = 4096;
    for (unsigned i = 1; i <= 6; i++) {
        setup(); fail_map = i;
        assert(probe() != 0);
    }
    setup(); assert(!smps_list());
    setup(); db[1] = 0; assert(probe() == 4 && smps_list());
    setup(); db[3] = 0xffff0000; assert(!lookup("ldod2") && smps_list());
    setup(); db[2] |= 1u << 16; assert(!lookup("ldod2"));
    setup(); db[40] |= 1; assert(!lookup("ldod10"));
    setup(); db[40] = db[46]; assert(probe() == 4);
    setup(); db[64] = 0x40100;
    db[3] = 6u << 16;
    memcpy(db + 66, db + 60, 24);
    assert(!probe());
    db[70] = 0x40200; assert(!lookup("smpb12"));
    db[70] = db[64] = 0x40400; assert(!lookup("smpb12"));
    db[70] = db[64] = 0x40100;
    db[66] ^= 1; assert(!lookup("smpb12"));
    db[66] ^= 1; db[3] = 7u << 16;
    memcpy(db + 72, db + 60, 24);
    assert(!lookup("smpb12"));
    memcpy(db + 72, db + 36, 24);
    assert(!lookup("ldod10"));
    setup(); db[37] |= 1u << 24; assert(!lookup("ldod10"));
    setup(); ref = ~0u; assert(probe() == 2 && maps == 4);
    setup(); bcr = 1; assert(probe() == 2);
    setup(); mp[6] = 0; assert(probe() == 2);
    setup(); mp[1] = ~0u; assert(probe() == 2);
    setup(); hc[0xc110/4] = 0x2000; assert(probe() == 3);
    setup(); hc[0xc208/4] |= 0x40; assert(probe() == 3);
    setup(); hc[1] = 5u << 24; assert(probe() == 3);
    setup(); hc[OP/4+1] = 1; assert(probe() == 3);
    for (int i = 0; i < 6; i++) {
        setup(); PORT(i) |= 1; assert(probe() == 3);
    }
    puts("HS2 preflight tests passed");
    return 0;
}
#endif
