/* APPS-SMMU model. Check writes at publication time, not just final state. */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define Q8B_PLATFORM_TEST
#if defined(Q8B_LAB) && !defined(Q8B_LAB_OFFLINE)
#define LIVE_ONLY
#endif
static const char *scenario;
#define CASE(s) (!strcmp(scenario, s))
#define TEST_PA UINT64_C(0x81000000)
#define TEST_VA 0x5c000000U
#define WORD(off) registers[(off) / 4]
#define BANK(n) ((128U + (n)) << 12)
#define MATCH(n) (0x800U + 4U * (n))
#define ROUTE(n) (0xc00U + 4U * (n))
static uint32_t registers[0x100000/4];
static uint64_t memory[7 * 512] __attribute__((aligned(4096)));
static unsigned pinned, writes, published, restored;
#ifndef LIVE_ONLY
static unsigned syncs, waits, publications, cbar_writes, quiesced;
#endif
static unsigned chosen_cb, chosen_route;

static int q8b_hold(uintptr_t *va, uint64_t *pa) {
    assert(!pinned);
    if (CASE("oom")) return -1;
    pinned = 1;
    /* The free slot was claimed while allocating our page tables. */
    if (CASE("claim")) WORD(MATCH(chosen_route)) = 0x80000678;
    *va = (uintptr_t)memory;
    *pa = CASE("unaligned") ? TEST_PA + 1 :
          CASE("overflow") ? (1ULL << 36) - 4096 : TEST_PA;
    return 0;
}
static int q8b_release(void) {
    assert(pinned && !published);
    if (writes) assert(restored && !WORD(BANK(chosen_cb)));
    pinned = 0;
    return 0;
}
#ifndef LIVE_ONLY
static void usleep(unsigned us) { assert(us && ++waits < 10000); }
#endif
static uintptr_t hw_device_map(uintptr_t va, uintptr_t pa, unsigned size) {
    assert(va == TEST_VA && pa == 0x15000000U && size == sizeof(registers));
    return CASE("no-map") ? 0 : va;
}
static uint32_t hw_rd(uintptr_t base, unsigned off) {
    assert(base == TEST_VA && !(off & 3U) && off < sizeof(registers));
    if (off == BANK(chosen_cb) + 0x7f4 && CASE("stuck")) return 1;
    /* FSR.FORMAT reports the active translation format, even without faults.
     * True fault bits may arrive before or just after publishing the SID. */
    if (off == BANK(chosen_cb) + 0x58 && (WORD(BANK(chosen_cb)) & 1)) {
        if (CASE("fsr-trans")) return 0x402;
        if (CASE("fsr-perm")) return 0x408;
        if (CASE("fsr-stall")) return 0x40000400;
        if (CASE("fsr-late") && published) return 0x402;
        return 0x400;
    }
    return WORD(off);
}

#ifndef LIVE_ONLY
/* The only permitted translation is four data pages starting at IOVA
 * 0x40000000. No writable TX page, executable page or table self-map. */
static void check_tables(void) {
    assert(pinned);
    assert(WORD(BANK(chosen_cb) + 0x20) == TEST_PA);
    for (unsigned i = 0; i < 512; ++i) {
        assert(memory[i] == (i == 1 ? TEST_PA + 4096 + 3 : 0));
        assert(memory[512+i] == (!i ? TEST_PA + 8192 + 3 : 0));
        uint64_t leaf = memory[1024+i];
        if (i >= 4) {
            assert(!leaf);
            continue;
        }
        assert((leaf & 0x0000fffffffff000ULL) == TEST_PA + (3+i)*4096);
        assert((leaf & 0x403) == 0x403 && ((leaf >> 53) & 3) == 3);
        assert(((leaf >> 7) & 1) == (i < 2));
    }
}
static void hw_wr(uintptr_t base, unsigned off, uint32_t v) {
    assert(base == TEST_VA && !(off & 3U) && off < sizeof(registers));
    ++writes;
    if (CASE("reject-s2cr") && off == ROUTE(chosen_route) && v == chosen_cb) return;
    if (CASE("cb")) assert(off != ROUTE(chosen_route));
    if (CASE("cb") || CASE("s2cr")) assert(off != MATCH(chosen_route));
    if (CASE("ignore-fault") && off == ROUTE(chosen_route) && v == 0x20000) return;
#ifdef Q8B_PREFLIGHT
    assert(off != MATCH(chosen_route) && off != ROUTE(chosen_route));
#endif
    /* An inactive CBAR reset value is not safe to replay on SC8280XP.
     * Detach the stream, disable translation, sync and restore TTBR
     * before reverting CBA2R or releasing the pinned storage. */
    if (off == 0x1000 + chosen_cb*4) {
        assert(v == 0x1f300 && !cbar_writes);
        cbar_writes++;
    }
    if (off == BANK(chosen_cb) && !v) {
        assert(!published && !WORD(MATCH(chosen_route)));
        quiesced++;
    }
    if (off == 0x1800 + chosen_cb*4 && !v) {
        assert(quiesced == 2 && syncs && !WORD(BANK(chosen_cb)));
        assert(WORD(BANK(109)+0x20) == 0x14794040);
        assert(WORD(BANK(109)+0x24) == 0x96f81568);
        restored++;
    }
    if (off == MATCH(chosen_route)) {
        if (v) {
            assert(v == 0x80000563 && WORD(ROUTE(chosen_route)) == chosen_cb);
            assert(WORD(BANK(chosen_cb)) & 1);
            assert(syncs);
            check_tables();
            if (CASE("reject-smr")) return;
        }
        if (CASE("refuse-detach") && !v && published) return;
        if (CASE("share-after-bind") && v) {
            WORD(MATCH(161)) = 0x80000654;
            WORD(ROUTE(161)) = chosen_cb;
        }
        published = !!v;
        publications += published;
    } else {
        unsigned cb = BANK(chosen_cb);
        assert(off == ROUTE(chosen_route) || off == 0x1000 + chosen_cb*4 ||
               off == 0x1800 + chosen_cb*4 || (off >= cb && off < cb + 4096));
        if (off == cb + 0x7f0) syncs++;
        if (off == cb + 0x38 && v && CASE("reject-mair")) return;
    }
    WORD(off) = v;
}
#endif
#include "../q8b_smmu.c"

int main(int argc, char **argv) {
    assert(argc == 2);
    scenario = argv[1];
    /* Real SC8280XP geometry. Disabled banks can contain stale state. */
    WORD(0) = 0x210406;
    WORD(0x20) = 0x4c017ea2;
    WORD(0x24) = 0x6000006e;
    WORD(0x28) = 0x5111;
    chosen_cb = 109;
    chosen_route = 127;
    WORD(BANK(109)) = 0x02074502;
    WORD(BANK(109)+0x20) = 0x14794040;
    WORD(BANK(109)+0x24) = 0x96f81568;
    if (CASE("sid-high")) WORD(MATCH(161)) = 0x80000563;
    if (CASE("limit")) for (unsigned i=0; i<128; ++i) WORD(MATCH(i)) = 0x80000123;
    if (CASE("sid")) WORD(MATCH(32)) = 0x80000563;
    if (CASE("masked")) WORD(MATCH(55)) = 0x80030560;
    if (CASE("no-smr")) for (unsigned i=0; i<162; ++i) WORD(MATCH(i)) = 0x80000123;
    if (CASE("no-cb")) for (unsigned i=0; i<110; ++i) WORD(BANK(i)) = 1;
    if (CASE("no-s1")) WORD(0x20) &= ~(1U << 30);
    if (CASE("no-4k")) WORD(0x28) &= ~(1U << 12);
    if (CASE("reserved")) {
        WORD(MATCH(161)) = 0x80000123;
        WORD(ROUTE(161)) = 109;
        WORD(BANK(108)) = 1;
        WORD(BANK(107)+0x58) = 0x402;
        WORD(0x1000 + 106*4) = 0x10000;
        WORD(0x1800 + 105*4) = 1;
        chosen_cb = 104;
        WORD(MATCH(127)) = 0x80000010;
        chosen_route = 126;
    }
    memset(memory, 0xa5, sizeof(memory));
#ifdef LIVE_ONLY
    /* hw_wr isn't even defined for this build. */
    int rc = q8b_lab_snapshot();
    if (CASE("no-map")) assert(rc);
    else assert(!rc);
    assert(!pinned && !writes);
    if (!rc) {
        rc = q8b_lab_tables();
        if (CASE("oom") || CASE("overflow")) assert(rc);
        else assert(!rc && memory[1] == TEST_PA + 4096 + 3);
    }
    assert(!pinned && !writes && !published);
#elif defined(Q8B_LAB_OFFLINE)
    unsigned stage = CASE("cb") ? 1 : CASE("s2cr") ? 2 : 3;
    if (CASE("ignore-fault")) WORD(ROUTE(chosen_route)) = 0x20000;
    int rc = q8b_lab_route(stage);
    if (CASE("sid-high") || CASE("masked")) {
        assert(rc < 0 && !pinned && !writes && !published);
    } else if (CASE("refuse-detach") || CASE("share-after-bind")) {
        assert(rc == -2 && pinned && !restored && qup.poison);
        assert(published == CASE("refuse-detach"));
        assert(WORD(ROUTE(chosen_route)) == chosen_cb);
        assert(WORD(BANK(chosen_cb)) & 1);
    } else {
        if (CASE("ignore-fault") || CASE("reject-smr") || CASE("reject-s2cr")) assert(rc);
        else assert(!rc);
        assert(!pinned && writes && !published && restored == 1);
        assert(publications == (stage == 3 && !CASE("reject-smr") && !CASE("reject-s2cr")));
        assert(WORD(ROUTE(chosen_route)) == (CASE("ignore-fault") ? chosen_cb : 0));
    }
#else
    uintptr_t va = 0;
    uint32_t iova = 0;
    int rc = q8b_smmu_map(&va, &iova);
    bool replaced = CASE("owner-changed") || CASE("route-changed");
    if (CASE("preflight")) {
        assert(!rc && !va && !iova && !published && !pinned && syncs == 2);
    } else if (CASE("share-after-bind")) {
        assert(rc == -2 && pinned && !published && !restored && qup.poison);
    } else if (CASE("ok") || CASE("reserved") || CASE("refuse-detach") || replaced) {
        assert(!rc && published && pinned);
        assert(va == (uintptr_t)memory+12288 && iova == 0x40000000);
        check_tables();
        char status[192];
        q8b_smmu_status(status, sizeof(status));
        assert(strstr(status, "mapped=1") && strstr(status, "iova=40000000"));
        assert(strstr(status, "fsr=400 faults=0 "));
        assert(q8b_smmu_valid());
        WORD(BANK(chosen_cb)+0x20) ^= 0x1000;
        assert(!q8b_smmu_valid());
        WORD(BANK(chosen_cb)+0x20) ^= 0x1000;
        unsigned before_unmap = writes;
        if (CASE("owner-changed")) WORD(MATCH(chosen_route)) = 0x80000678;
        if (CASE("route-changed")) {
            WORD(MATCH(chosen_route)) = 0;
            WORD(ROUTE(chosen_route)) = 25;
            published = 0;
        }
        rc = q8b_smmu_unmap();
        assert(!q8b_smmu_valid());
        if (CASE("ok")) {
            assert(!rc && !pinned);
            restored = quiesced = syncs = 0;
            assert(!q8b_smmu_map(&va, &iova) && q8b_smmu_valid());
            assert(qup.cb == chosen_cb && publications == 2);
            assert(!q8b_smmu_unmap() && !pinned);
        }
        if (replaced) assert(writes == before_unmap);
        if (CASE("refuse-detach") || replaced) {
            assert(rc == -2 && pinned && published == !CASE("route-changed"));
            unsigned before = writes;
            assert(q8b_smmu_map(&va, &iova) < 0 && writes == before);
        } else assert(!rc);
    } else if (!strncmp(scenario, "fsr-", 4)) {
        assert(rc == -1 && !published && !pinned && !va && !iova);
        assert(publications == (unsigned)CASE("fsr-late") && syncs == 2);
    } else if (CASE("stuck")) {
        assert(rc == -2 && waits && waits <= 40 && !published);
    } else {
        assert(rc == -1);
        if (!CASE("reject-smr") && !CASE("reject-mair")) assert(!writes);
    }
    if (CASE("claim")) assert(WORD(MATCH(chosen_route)) == 0x80000678);
    assert(WORD(0) == 0x210406);
    if (rc != -2) {
        assert(!pinned && !published);
        if (writes) {
            assert(!WORD(MATCH(chosen_route)) && !WORD(ROUTE(chosen_route)));
            assert(!WORD(BANK(chosen_cb)) && restored == 1);
            assert(cbar_writes == 1 && WORD(0x1000 + chosen_cb*4) == 0x1f300);
            assert(!WORD(0x1800 + chosen_cb*4));
            if (chosen_cb != 109) assert(WORD(BANK(109)) == 0x02074502);
            assert(WORD(BANK(109) + 0x20) == 0x14794040);
            assert(WORD(BANK(109) + 0x24) == 0x96f81568);
        }
    } else assert(pinned);
#endif
    printf("Gaokun3 QUP SMMU %s passed\n", scenario);
    return 0;
}
