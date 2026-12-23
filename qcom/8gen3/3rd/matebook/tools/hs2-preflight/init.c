/* SPDX-License-Identifier: GPL-2.0-only */
/* Explicit Gaokun3 HS2-only experiment. Power must be
 * confirmed independently: neither CMD DB nor GCC can confirm an LDO.
 * No reset-controller, regulator, clock or USB controller writes.
 * Based on Linux phy-qcom-snps-femto-v2.c qcom_snps_hsphy_init,
 * restricted to the exact captured handoff where all other fields match. */
#ifndef INIT_TEST
#include <unistd.h>
#define PREFLIGHT_NO_MAIN
#include "preflight.c"
#endif

#define PHY 0x5a079000UL
#define ONCE "--hs2-once-rails-confirmed"
enum index_hs2 { UTMI0, UTMI1, UTMI5, CMN0, CMN1, CMN2, CTRL1, CTRL2, CFG0, REFCLK, NREG };
static const unsigned char offsets[NREG] = {0x3c,0x40,0x50,0x54,0x58,0x5c,0x60,0x64,0x94,0xa0};
static const unsigned char expected[NREG] = {1,0,0,0x8c,0x3b,0xc1,1,6,0,2};
static const struct step {
    unsigned index, mask, bits;
} steps[] = {
    {CFG0, 2, 2},       /* common override */
    {UTMI5, 2, 2},      /* POR */
    {CTRL2, 12, 12},    /* force SUSPEND_N high; UTMI0.SLEEPM already high */
    {CMN0, 4, 0},       /* clear SIDDQ */
    {UTMI5, 2, 0},
    {CTRL2, 8, 0},
    {CFG0, 2, 0},
};

#ifndef INIT_TEST
static void store_phy(unsigned index, uint32_t value)
{
    __asm__ volatile("dmb sy" ::: "memory");
    *(volatile uint32_t *)(PHY + offsets[index]) = value;
    __asm__ volatile("dsb sy" ::: "memory");
}
#endif

static uint32_t mirror(uint32_t byte)
{
    return byte * 0x01010101u;
}

static int matches(const unsigned char *state)
{
    for (unsigned i = 0; i < NREG; ++i)
        if (rd(PHY + offsets[i]) != mirror(state[i])) return 0;
    return 1;
}

/* Require the exact observed running controller. Never acknowledge status
 * or touch the event ring. No diagnostic I/O inside the write sequence. */
static int still_idle(void)
{
    if (rd(MP + 4) != 0xf822f000u || rd(BCR) || rd(REF) != 1 ||
        rd(MP + 0x10) != 0x221 || rd(MP + 0x18) != 1 || rd(MP + 0x1c) != 1 ||
        rd(MP + 0x24) != 0x105 || rd(MP + 0x3c) != 1 || rd(MP + 0x50) ||
        rd(MP + 0x84) != 1 || rd(MP + 0x88) != 1 ||
        rd(HC + 0xc120) != 0x33313130 || rd(HC + 0xc110) != 0x101005 ||
        rd(HC + 0xc208) != 0x102500 || rd(HC + 4) >> 24 != 6)
        return 0;
    unsigned caplen = rd(HC) & 255;
    if (caplen < 0x20 || (caplen & 3)) return 0;
    uintptr_t op = HC + caplen;
    if (rd(op) != 1 || rd(op + 4) != 0) return 0;
    for (unsigned i = 0; i < 6; i++)
        if (rd(op + 0x400 + i * 16) != 0x2a0) return 0;
    return 1;
}

/* The Linux RMW preserves the high 24 bits of readl. Accept success only
 * when hardware mirrors the new low byte back onto all four lanes. */
static int update(unsigned i, unsigned mask, unsigned bits, unsigned before, unsigned *attempted)
{
    uint32_t old = rd(PHY + offsets[i]);
    if (old != mirror(before)) return 0;
    uint32_t value = (old & ~mask) | (bits & mask);
    if (attempted) *attempted |= 1u << i;
    store_phy(i, value);
    return rd(PHY + offsets[i]) == mirror(value & 255);
}

/* Never reassert POR or SIDDQ. Only release bits this invocation attempted
 * to assert, and only if the current word matches the known asserted value. */
static int release(unsigned attempted)
{
    int ok = 1;
    for (unsigned i = 4; i < 7; i++) {
        const struct step *s = steps + i;
        if (!(attempted & (1u << s->index))) continue;
        unsigned clear = expected[s->index], held = clear | s->mask;
        if (rd(PHY + offsets[s->index]) == mirror(clear)) continue;
        if (!update(s->index, s->mask, 0, held, NULL)) ok = 0;
    }
    return ok;
}

static int initialize(unsigned page)
{
    if (!still_idle() || !page_map(PHY, 0x088e9000UL, page) || !still_idle())
        return 5;
    if (!matches(expected) || !matches(expected) || !still_idle()) return 6;
    unsigned char state[NREG];
    memcpy(state, expected, sizeof state);
    unsigned attempted = 0;
    for (unsigned n = 0; n < sizeof steps / sizeof steps[0]; n++) {
        const struct step *s = steps + n;
        unsigned i = s->index;
        if (!update(i, s->mask, s->bits, state[i], n < 3 ? &attempted : NULL)) {
            int ok = release(attempted);
            printf("hs2 unconfirmed step=%u release=%s\n", n + 1, ok ? "ok" : "unconfirmed");
            return ok ? 7 : 8;
        }
        state[i] = (state[i] & ~s->mask) | (s->bits & s->mask);
    }
    return matches(state) ? 0 : 9;
}

static int exact_resources(void)
{
    return hs2_exact_resources(DB, rd);
}

#ifndef HS2_BOOT
static int command(int argc, char **argv)
{
    if (argc != 1 && (argc != 2 || strcmp(argv[1], ONCE))) return 2;
    if (getuid() != 0) return 1;
    int rc = probe();
    if (rc || argc == 1) {
        printf("preflight=%d phy_access=0\n", rc);
        return rc;
    }
    if (!exact_resources()) {
        printf("preflight=resource-mismatch phy_access=0\n");
        return 4;
    }
    unsigned page = board_page();
    if (page != 4096 && page != 16384 && page != 65536) return 1;
    rc = initialize(page);
    printf("hs2 sequence=%d check usb0 ports and devices\n", rc);
    return rc;
}
#ifndef INIT_TEST
int main(int argc, char **argv)
{
    return command(argc, argv);
}
#endif
#endif
