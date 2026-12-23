/* SPDX-License-Identifier: GPL-2.0-only */
#define INIT_TEST
#include "test.c"
static unsigned uid;
#define getuid() uid
static void store_phy(unsigned index, uint32_t value);
#include "init.c"

static uint32_t regs[NREG];
static unsigned writes, reads, fail, mismatch, stuck, no_mirror;
static uint32_t read_phy(uintptr_t addr)
{
    assert(maps == (page == 65536 ? 6u : 7u));
    for (unsigned i = 0; i < NREG; ++i)
        if (addr == PHY + offsets[i])
            return regs[i] ^ (++reads == mismatch ? 1u : 0u);
    assert(0);
    return 0;
}

static void store_phy(unsigned i, uint32_t value)
{
    assert(i == CFG0 || i == UTMI5 || i == CTRL2 || i == CMN0);
    assert((value & 0xffffff00u) == (regs[i] & 0xffffff00u));
    uint32_t diff = regs[i] ^ value;
    assert(diff == (i == CMN0 ? 4u : i == CTRL2 ? 8u : 2u));
    if (i == CMN0) {
        assert(!(value & 4) && regs[CFG0] == mirror(2) &&
               regs[CTRL2] == mirror(14) && regs[UTMI5] == mirror(2));
    }
    writes++;
    if (writes == fail || (stuck && writes > fail)) return;
    regs[i] = no_mirror ? value : mirror(value & 255);
}

static void reset(void)
{
    setup();
    uid = writes = reads = fail = mismatch = stuck = no_mirror = 0;
    db[40] = 0x41200;
    db[46] = 0x41100;
    db[52] = 0x42b00;
    db[58] = 0x41d00;
    db[64] = 0x40100;
    db[3] = 6u << 16;
    memcpy(db + 66, db + 60, 24);
    mp[0x24/4] = 0x105;
    mp[0x3c/4] = mp[0x84/4] = mp[0x88/4] = 1;
    hc[0xc120/4] = 0x33313130;
    hc[0xc110/4] = 0x101005;
    hc[0xc208/4] = 0x102500;
    for (int i = 0; i < NREG; i++) regs[i] = mirror(expected[i]);
}

#define BOOT_TEST
static unsigned allow, machine, owner, calls;
static int gate(void) { return allow; }
static int gaokun(void) { return machine; }
static int reset_calls, mode = 1;
static int usb_ready(void) { return ++calls <= owner ? mode : 0; }
static int request_reset(void) { ++reset_calls; return 0; }
#include "boot.c"

static void test_boot(void)
{
    char *args[] = {"hs2-boot", "--boot"};
    char *invalid[] = {"hs2-boot", ONCE};
    char key[] = "gaokun3-hs2-v1\n";
    assert(enabled(key, sizeof key - 1) && !enabled(key, sizeof key));
    key[0] = '?';
    assert(!enabled(key, sizeof key - 1));
    assert(board("radxa-dragon-qcom8gen3", 1600, 2560));
    assert(!board("other", 1600, 2560));
    assert(!board("radxa-dragon-qcom8gen3", 2560, 1600));
    char reply[2048] = "scans=137 roots=10 connected=00000040 changes=00000000\n"
        "mp=ready usb2_susphy=f->0 skip=0 source=marker\n"
        "hc0 usb2-mp mapped=1 present=1 failed=0 ports=6\n";
    assert(!owner_idle(NULL) && !owner_idle(reply));
    for (unsigned p = 1; p <= 6; ++p)
        snprintf(reply + strlen(reply), sizeof reply - strlen(reply),
            "root=%u hc=0 port=%u PORTSC=000002a0 ccs=0 pp=1 ped=0 pls=5 speed=0 csc=0 oc=0"
            " boot=000002a0 psc=0 acks=0 up=0 down=0 seen_ccs=0 seen=00000000 change=00000000\n", p, p);
    assert(owner_idle(reply) && owner_mode(reply) == 1);
    char key2[] = "gaokun3-hs2-reset-v1\n";
    assert(reset_enabled(key2, sizeof key2 - 1) && !reset_enabled(key2, sizeof key2));
    strcat(reply, "hs2-reset=pending bcr=0 step=0 writes=0 release=0\n");
    assert(owner_mode(reply) == 2);
    strcat(reply, "extra\n");
    strstr(reply, "pending")[0] = 'X';
    assert(!owner_mode(reply));
    strstr(reply, "seen_ccs=0")[9] = '1';
    assert(!owner_idle(reply));

    reset();
    assert(boot_check(2, invalid) == 10);
    uid = 100;
    assert(boot_check(2, args) == 11);
    uid = 0;
    assert(boot_check(2, args) == 12);
    allow = 1;
    assert(boot_check(2, args) == 13);
    machine = 1;
    assert(boot_check(2, args) == 14 && !maps);
    owner = calls + 1;
    assert(boot_check(2, args) == 15 && !reads);
    owner = 100;
    allow = 2;
    reset(); assert(boot_check(2, args) == 14 && !maps);
    mode = 2;
    reset(); assert(!boot_check(1, args) && !reset_calls && !reads);
    reset(); assert(!boot_check(2, args) && reset_calls == 1 && !reads && !writes);
    allow = mode = 1;
    reset(); assert(!boot_check(1, args) && !reads && !writes);
    reset(); PORT(2) |= 1; assert(boot_check(2, args) == 3 && !reads);
    reset(); db[40] = 0x41300; assert(boot_check(2, args) == 4 && !reads);
    reset(); regs[CMN0] = mirror(0x88); assert(boot_check(2, args) == 6 && !writes);
    reset(); assert(!boot_check(2, args) && writes == 7);
    maps = 0;
    assert(boot_check(2, args) == 6 && writes == 7);
}

int main(void)
{
    char *args[] = {"gk-hs2-init", ONCE};
    char *invalid[] = {"gk-hs2-init", "--write"};
    page = 4096;
    test_boot();
    reset(); assert(board_marker("gaokun3-usb-mp-v1\n", 18) && !smps_list());
    assert(command(2, invalid) == 2 && !maps);
    assert(command(3, args) == 2 && !maps);
    uid = 100; assert(command(2, args) == 1 && !maps);
    reset(); assert(!command(1, args) && !reads && !writes);
    reset(); db[1] = 0; assert(command(2, args) == 4 && !reads);
    reset(); db[40] = 0x41300; assert(command(2, args) == 4 && !reads);
    reset(); fail_map = 7; assert(command(2, args) == 5 && !reads);
    reset(); mp[0x3c/4]++; assert(command(2, args) == 5 && !reads);
    reset(); PORT(4) |= 1; assert(command(2, args) == 3 && !reads);
    for (unsigned i = 1; i <= 2 * NREG; i++) {
        reset(); mismatch = i; assert(command(2, args) == 6 && !writes);
    }
    for (unsigned i = 1; i <= 7; i++) {
        reset(); fail = i; assert(command(2, args) == 7);
        assert(!regs[CFG0] && !regs[UTMI5] && regs[CTRL2] == mirror(6));
        reset(); mismatch = 2 * NREG + 2 * i - 1; assert(command(2, args) == 7);
        reset(); mismatch = 2 * NREG + 2 * i; assert(command(2, args) == 7);
    }
    reset(); fail = 4; stuck = 1; assert(command(2, args) == 8);
    reset(); no_mirror = 1; assert(command(2, args) == 8 && writes == 1);
    reset(); mismatch = 2 * NREG + 15; assert(command(2, args) == 9);
    for (page = 4096; page <= 65536; page *= 4) {
        reset(); assert(!command(2, args) && writes == 7);
        assert(regs[CMN0] == mirror(0x88) && !regs[UTMI5] && !regs[CFG0]);
        maps = 0;
        assert(command(2, args) == 6 && writes == 7);
    }
    puts("HS2 guarded sequence tests passed");
    return 0;
}
