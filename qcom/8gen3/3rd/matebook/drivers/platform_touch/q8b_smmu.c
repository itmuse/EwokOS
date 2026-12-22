/* SC8280XP APPS SMMUv2. Serial boot owner, before soundd/NPU. Do not
 * change global fault policy or share a bank with another stream.
 * Like soundd, use a 32-bit stage-one input, 4 KiB translation granule
 * independent of CPU page size, noncacheable tables and buffers. */
#include "q8b_smmu.h"
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

/* ARM SMMUv2 CB_FSR. FORMAT[10:9] describes the translation table
 * format (0x400 for AArch64), independent of fault indications. */
#define QUP_FSR_FAULT 0xc00001feU
#ifndef Q8B_PREFLIGHT_CB
#define Q8B_PREFLIGHT_CB 109U
#endif
/* Some Qualcomm hypervisors mishandle SMR/S2CR writes beyond the
 * architected range. See Linux arm-smmu-qcom.c qcom_smmu_cfg_probe.
 * Still inspect every reported SMR for pre-existing ownership. */
#define QUP_WRITE_SLOTS 128U
#define QUP_FAULT_ROUTE (2U << 16)
#if defined(Q8B_LAB) && !defined(Q8B_LAB_OFFLINE)
#define QUP_READ_ONLY
#endif
#define QUP_SID 0x563U
#define QUP_IOVA 0x40000000U
#define QUP_PAGE 4096U
#define QUP_BYTES (7U * QUP_PAGE)
#define QUP_VALID (1U << 31)
#define QUP_SMR(i) (0x800U + 4U * (i))
#define QUP_ROUTE(i) (0xc00U + 4U * (i))

#ifndef Q8B_PLATFORM_TEST
#include "gaokun_hw.h"
#include <ewoksys/ipc_buffer.h>
static ipc_buffer_t region;
static ipc_dma_pin_t lease;

/* Hold all seven pages for the lifetime of the route. The kernel's
 * device hold quarantines the backing on an unexpected driver exit. */
static int q8b_hold(uintptr_t *va, uint64_t *pa) {
    if (ipc_buffer_alloc_dma(QUP_BYTES, &region)) return -1;
    if (ipc_buffer_pin(region.handle, &lease)) {
        ipc_buffer_free(region.handle);
        return -1;
    }
    if (lease.size < QUP_BYTES || ipc_dma_begin(lease)) {
        ipc_buffer_unpin(lease);
        ipc_buffer_free(region.handle);
        return -1;
    }
    *va = (uintptr_t)region.addr;
    *pa = lease.phys;
    return 0;
}
static int q8b_release(void) {
    return ipc_dma_end(lease) || ipc_buffer_unpin(lease) ||
        ipc_buffer_free(region.handle);
}
#endif

typedef struct { unsigned off; uint64_t old; bool wide; } qup_saved_t;
static struct {
    uintptr_t mmio;
    unsigned cb, slot, base, gr1, count, step, routes;
    uint32_t control, old_route, old_ctrl, old_cbar;
    uint64_t ttbr;
    /* Only a bank fully retired by this process can retain an S1 CBAR. */
    unsigned retired_base;
    bool held, ready, poison, bank, route, publish;
    qup_saved_t saved[10];
} qup;

static uint32_t qr(unsigned off) { return hw_rd(qup.mmio, off); }
#ifndef QUP_READ_ONLY
static struct {
    unsigned offset;
    uint64_t expected, actual;
} mismatch;

#if defined(Q8B_LAB_OFFLINE) && !defined(Q8B_PLATFORM_TEST)
#include "lab_trace.h"
#define TRACE(...) LAB_TRACE(__VA_ARGS__)
#elif defined(Q8B_PREFLIGHT) || defined(Q8B_LAB_OFFLINE)
#define TRACE(...) do { printf(__VA_ARGS__); fflush(stdout); } while (0)
#else
#define TRACE(...) ((void)0)
#endif
static int qverify(unsigned off, uint64_t expected, uint64_t actual, uint64_t mask) {
#ifdef Q8B_LAB_OFFLINE
    TRACE("route verify step=%u off=%x actual=%llx mask=%llx\n",
          qup.step,off,(unsigned long long)actual,(unsigned long long)mask);
#endif
    if (!((actual ^ expected) & mask)) return 0;
    if (!mismatch.offset) {
        mismatch.offset = off;
        mismatch.expected = expected;
        mismatch.actual = actual;
    }
    TRACE("verify failed off=%x expected=%llx actual=%llx\n", off,
        (unsigned long long)expected, (unsigned long long)actual);
    return -1;
}

static uint64_t qr64(unsigned off) {
#ifdef Q8B_PLATFORM_TEST
    return qr(off) | ((uint64_t)qr(off + 4) << 32);
#else
    uint64_t v = *(volatile uint64_t *)(qup.mmio + off);
    __asm__ volatile("dmb oshld" ::: "memory");
    return v;
#endif
}

/* Shared QUP0 SID: Bluetooth SE2 must remain in FIFO mode as configured
 * in bsp_bt_uart.c. These checks detect conflicting routes, not other
 * bus masters sharing a SID. Never enable another QUP0 DMA client. */
static bool qconflict(unsigned cb);
static bool safe_route_write(unsigned off, uint32_t val) {
    if (off != QUP_ROUTE(qup.slot) && off != QUP_SMR(qup.slot)) return true;
    if (qup.slot >= QUP_WRITE_SLOTS || qr(0) != qup.control) return false;
    uint32_t match = qr(QUP_SMR(qup.slot)), target = qr(QUP_ROUTE(qup.slot));
    if (off == QUP_SMR(qup.slot) && !val)
        return match == (QUP_VALID | QUP_SID) && target == qup.cb;
    if (match || qconflict(qup.cb)) return false;
    if (off == QUP_SMR(qup.slot))
        return val == (QUP_VALID | QUP_SID) && target == qup.cb &&
               qr(qup.base) == 0x27 && !(qr(qup.base + 0x58) & QUP_FSR_FAULT);
    return (val == qup.cb && target == qup.old_route) ||
           (val == qup.old_route && target == qup.cb);
}

static int qw(unsigned off, uint32_t val) {
    TRACE("step=%u wr %x=%x\n",qup.step,off,val);
    if (!safe_route_write(off,val)) {
        TRACE("route denied off=%x slot=%u ownership changed\n",off,qup.slot);
        return -1;
    }
    hw_wr(qup.mmio, off, val);
#ifdef Q8B_LAB_OFFLINE
    TRACE("route wrote off=%x reading back\n",off);
#endif
    unsigned mask = off == qup.base + 0x10 ? 0x3801fU : UINT32_MAX;
    return qverify(off, val, qr(off), mask);
}

static int qw64(unsigned off, uint64_t val) {
    TRACE("step=%u wr64 %x=%llx\n",qup.step,off,(unsigned long long)val);
#ifdef Q8B_PLATFORM_TEST
    hw_wr(qup.mmio, off, (uint32_t)val);
    hw_wr(qup.mmio, off + 4, (uint32_t)(val >> 32));
#else
    __asm__ volatile("dmb oshst" ::: "memory");
    *(volatile uint64_t *)(qup.mmio + off) = val;
    __asm__ volatile("dsb sy" ::: "memory");
#endif
#ifdef Q8B_LAB_OFFLINE
    TRACE("route wrote64 off=%x reading back\n",off);
#endif
    return qverify(off, val, qr64(off), UINT64_MAX);
}

static int qsave(unsigned off, uint64_t val, bool wide) {
    if (qup.count == sizeof(qup.saved)/sizeof(qup.saved[0])) return -1;
    qup.saved[qup.count++] = (qup_saved_t){off, wide ? qr64(off) : qr(off), wide};
    return wide ? qw64(off, val) : qw(off, (uint32_t)val);
}

/* Context-local invalidation, never global TLBI. */
static int qsync(void) {
    TRACE("step=%u sync CB%u\n",qup.step,qup.cb);
    hw_wr(qup.mmio, qup.base + 0x610, qup.cb + 1);
    TRACE("step=%u sync fence CB%u\n",qup.step,qup.cb);
    hw_wr(qup.mmio, qup.base + 0x7f0, UINT32_MAX);
#ifdef Q8B_LAB_OFFLINE
    TRACE("route fence issued cb=%u\n",qup.cb);
#endif
    for (unsigned n = 0; n < 20; n++) {
        if (!(qr(qup.base + 0x7f4) & 1U)) {
#ifdef Q8B_LAB_OFFLINE
            TRACE("route sync complete cb=%u\n",qup.cb);
#endif
            return 0;
        }
        usleep(100);
    }
    return -1;
}

#endif /* write helpers */

static bool qconflict(unsigned cb) {
    for (unsigned i = 0; i < qup.routes; ++i) {
        uint32_t m = qr(QUP_SMR(i));
        if (!(m & QUP_VALID)) continue;
        if (!((m ^ QUP_SID) & ~(m >> 16) & 0x7fffU) ||
                (qr(QUP_ROUTE(i)) & 0x300ffU) == cb) return true;
    }
    return false;
}

static bool qchoose(uint32_t id0, uint32_t id1, uint32_t id2) {
    unsigned shift = id1 >> 31 ? 16 : 12;
    unsigned pages = 2U << ((id1 >> 28) & 7U);
    unsigned banks = id1 & 255U, first = (id1 >> 16) & 255U;
    qup.routes = id0 & 255U;
    qup.gr1 = 1U << shift;
    if ((qup.control & 0x409U) != 0x400U ||
        !(id0 & (1U << 30)) || !(id0 & (1U << 27)) ||
        QUP_SID >= (1U << ((id0 >> 9) & 15U)) ||
        !qup.routes || banks <= first || banks > pages || ((pages + banks) << shift) > 0x100000 ||
        !(id2 & (1U << 12)) || (id2 & 15U) > 5 ||
        ((id2 >> 4) & 15U) > 5 || ((id2 >> 8) & 15U) > 5) return false;
    /* Allocate from the high end opposite soundd/NPU. Inactive context
     * registers have unknown reset contents. Require unused GR1 entries. */
    unsigned limit = qup.routes < QUP_WRITE_SLOTS ? qup.routes : QUP_WRITE_SLOTS;
    for (unsigned i = limit; i; --i) {
        if (qr(QUP_SMR(i-1))) continue;
        qup.slot = i-1;
        qup.old_route = qr(QUP_ROUTE(qup.slot));
        if (qup.old_route && qup.old_route != QUP_FAULT_ROUTE) continue;
        for (unsigned j = banks; j > first;) {
            unsigned cb = --j, base = (pages + cb) << shift;
            qup.old_cbar = qr(qup.gr1 + cb*4);
            if ((qup.old_cbar && (qup.retired_base != base ||
                    qup.old_cbar != 0x1f300U || qr(base))) ||
                qr(qup.gr1 + 0x800 + cb*4) ||
                qconflict(cb) || (qr(base + 0x58) & QUP_FSR_FAULT)) continue;
            qup.old_ctrl = qr(base);
            if (qup.old_ctrl & 1U) continue;
            qup.cb = cb;
            qup.base = base;
            return true;
        }
        break;
    }
    return false;
}

static bool qtables(uintptr_t va, uint64_t pa, uint32_t id2) {
    static const unsigned bits[] = {32,36,40,42,44,48};
    if ((id2 & 15U) > 5 || ((id2 >> 4) & 15U) > 5 ||
        !va || !pa || ((va | pa) & 4095U) || va > UINTPTR_MAX - QUP_BYTES ||
        pa > (1ULL << bits[id2 & 15U]) - QUP_BYTES ||
        pa > (1ULL << bits[(id2 >> 4) & 15U]) - QUP_BYTES) return false;
    volatile uint64_t *pt = (volatile uint64_t *)va;
    memset((void *)va, 0, QUP_BYTES);
    pt[QUP_IOVA >> 30] = (pa + QUP_PAGE) | 3U;
    pt[512] = (pa + 2U * QUP_PAGE) | 3U;
    for (unsigned i = 0; i < 4; i++) {
        /* NC, OSH, AF, nG, XN, PXN. TX pages are read-only. */
        pt[1024+i] = (pa + (i+3U)*QUP_PAGE) | (3ULL << 53) |
            (i < 2 ? 0xec3ULL : 0xe43ULL);
    }
#ifndef Q8B_PLATFORM_TEST
    __asm__ volatile("dsb sy" ::: "memory");
#endif
    for (unsigned i = 0; i < 1536; i++) {
        uint64_t expected = 0;
        if (i == 1) expected = (pa + 4096) | 3U;
        if (i == 512) expected = (pa + 8192) | 3U;
        if (i >= 1024 && i < 1028)
            expected = (pa + (i-1021U)*4096) | (3ULL << 53) |
                (i < 1026 ? 0xec3ULL : 0xe43ULL);
        if (pt[i] != expected) return false;
    }
    return true;
}

#ifdef Q8B_LAB
/* Live stages own only a private allocation. The live object contains
 * neither the SMMU write helpers nor any entry point to install a route. */
static int lab_ids(uint32_t *id2) {
    if (qup.held || qup.poison) return -1;
    if (!qup.mmio)
        qup.mmio = hw_device_map(0x5c000000U, 0x15000000U, 0x100000U);
    if (!qup.mmio) return -1;
    qup.control = qr(0);
    uint32_t id0 = qr(0x20), id1 = qr(0x24);
    *id2 = qr(0x28);
    printf("smmu control=%x id=%x/%x/%x sid=%x\n",qup.control,id0,id1,*id2,QUP_SID);
    return id0 == 0x4c017ea2U && id1 == 0x6000006eU && *id2 == 0x5111U &&
        (qup.control & 0x409U) == 0x400U ? 0 : -1;
}
int q8b_lab_snapshot(void) {
    uint32_t id2;
    if (lab_ids(&id2)) return -1;
    unsigned matches = 0, free_slots = 0;
    for (unsigned i = 0; i < 162U; ++i) {
        uint32_t m = qr(QUP_SMR(i));
        if (i < QUP_WRITE_SLOTS && !m) {
            uint32_t t = qr(QUP_ROUTE(i));
            if (!t || t == QUP_FAULT_ROUTE) ++free_slots;
        }
        if (!(m & QUP_VALID) || ((m ^ QUP_SID) & ~(m >> 16) & 0x7fffU)) continue;
        ++matches;
        printf("match slot=%u smr=%x s2cr=%x\n",i,m,qr(QUP_ROUTE(i)));
    }
    printf("routes=162 write_limit=%u free=%u matches=%u unmatched=fault\n",
            QUP_WRITE_SLOTS,free_slots,matches);
    if (!matches && qchoose(qr(0x20), qr(0x24), id2))
        printf("candidate_only slot=%u previous_s2cr=%x cb=%u\n",
               qup.slot,qup.old_route,qup.cb);
    return qr(0) == qup.control && matches <= 1 ? 0 : -1;
}
int q8b_lab_tables(void) {
    uintptr_t va;
    uint64_t pa;
    uint32_t id2;
    if (lab_ids(&id2) || q8b_hold(&va,&pa)) return -1;
    bool ok = qtables(va,pa,id2);
    int released = q8b_release() == 0;
    printf("table_check=%u pin_released=%d bytes=%u tx_iova=%x rx_iova=%x published=0\n",
        (unsigned)ok,released,QUP_BYTES,QUP_IOVA,QUP_IOVA+8192U);
    if (!released) qup.poison = true;
    return ok && released ? 0 : -1;
}
#endif

#ifndef QUP_READ_ONLY
int q8b_smmu_unmap(void) {
    bool ignored_fault = false;
    if (qup.poison) return -2;
    __atomic_store_n(&qup.ready, false, __ATOMIC_RELEASE);
    if (!qup.held) return 0;
    TRACE("rollback step=%u\n",qup.step);
#ifndef Q8B_PREFLIGHT
    if (qup.publish) {
        uint32_t value = qr(QUP_SMR(qup.slot));
        if (value && (value != (QUP_VALID | QUP_SID) ||
            qr(QUP_ROUTE(qup.slot)) != qup.cb || qw(QUP_SMR(qup.slot), 0))) goto retain;
    }
    if (qup.route) {
        uint32_t current = qr(QUP_ROUTE(qup.slot));
        if (qr(QUP_SMR(qup.slot))) goto retain;
        if (current != qup.old_route) {
            if (current != qup.cb) goto retain;
            if (qw(QUP_ROUTE(qup.slot), qup.old_route)) {
                /* Affected hypervisors ignore FAULT writes. Never try
                 * BYPASS. Only retire this bank after checking that no
                 * stream can match and the dormant entry is still ours. */
                if (qup.old_route != QUP_FAULT_ROUTE || qr(QUP_SMR(qup.slot)) ||
                    qr(QUP_ROUTE(qup.slot)) != qup.cb) goto retain;
                ignored_fault = true;
            }
        }
    }
#endif
    if (qup.bank) {
        if (qconflict(qup.cb) || qw(qup.base, 0) || qsync()) goto retain;
    }
    while (qup.count) {
        qup_saved_t s = qup.saved[--qup.count];
        /* Never write a non-stage-one CBAR on this SoC (see soundd).
         * Leave the bank disabled. Do not claim foreign S1 banks. */
        if (s.off == qup.gr1 + qup.cb*4 && (s.old & 0x30000U) != 0x10000U)
            continue;
        if (s.wide ? qw64(s.off, s.old) : qw(s.off, (uint32_t)s.old)) goto retain;
    }
    /* Disabled banks have indeterminate reset fields. Keep SCTLR zero. */
#ifdef Q8B_LAB_OFFLINE
    TRACE("route releasing pin ignored_fault=%u\n",(unsigned)ignored_fault);
#endif
    if (q8b_release()) goto retain;
    if (qup.bank && !ignored_fault) qup.retired_base = qup.base;
    qup.held = qup.bank = qup.publish = qup.route = false;
#ifdef Q8B_LAB_OFFLINE
    TRACE("route detached pin released ignored_fault=%u\n",(unsigned)ignored_fault);
#endif
    return ignored_fault ? -1 : 0;
retain:
    qup.poison = true;
#ifdef Q8B_LAB_OFFLINE
    TRACE("route quarantine cb=%u slot=%u storage retained\n",qup.cb,qup.slot);
#endif
    return -2;
}

static int map_stage(uintptr_t *pool_va, uint32_t *iova, unsigned stage) {
    (void)stage;
    uintptr_t va = 0;
    uint64_t pa = 0;
    if (qup.poison) return -2;
    if (qup.held || !pool_va || !iova) return -1;
    memset(&mismatch,0,sizeof(mismatch));
    qup.step = 1;
    if (!qup.mmio)
        qup.mmio = hw_device_map(0x5c000000U, 0x15000000U, 0x100000U);
    if (!qup.mmio) return -1;
    qup.step++;
    qup.control = qr(0);
    uint32_t id2 = qr(0x28);
    TRACE("route select stage=%u shared_sid=%x\n",stage,QUP_SID);
    if (qr(0x20) != 0x4c017ea2 || qr(0x24) != 0x6000006e || id2 != 0x5111)
        return -1;
    if (!qchoose(qr(0x20), qr(0x24), id2)) return -1;
#ifdef Q8B_LAB_OFFLINE
    TRACE("route selected slot=%u cb=%u previous=%x\n",qup.slot,qup.cb,qup.old_route);
#endif
#ifdef Q8B_PREFLIGHT
    if (qr(0x20) != 0x4c017ea2 || qr(0x24) != 0x6000006e || id2 != 0x5111 ||
            qup.cb != Q8B_PREFLIGHT_CB || qup.slot >= QUP_WRITE_SLOTS) return -1;
#endif
    qup.step++;
    if (q8b_hold(&va, &pa)) return -1;
    qup.held = true;
    qup.step++;
    if (!qtables(va, pa, id2)) goto fail;
    unsigned cb = qup.cb, base = qup.base, route = QUP_ROUTE(qup.slot);
    unsigned smr = QUP_SMR(qup.slot), cbar = qup.gr1 + 4*cb;
    uint64_t asid = (uint64_t)(cb+1) << 48;
    qup.step++;
    if (qr(0) != qup.control || qr(smr) || qr(route) != qup.old_route ||
        qr(base) != qup.old_ctrl || qr(cbar) != qup.old_cbar ||
        qr(cbar+0x800) || qconflict(cb)) goto fail;
    if ((!qup.old_cbar && qsave(cbar, 0x1f300U, false)) ||
        qsave(cbar+0x800, 1, false)) goto fail;
    qup.bank = true;
    qup.step++;
    if (qw(base, 0) ||
        qsave(base+0x10, (7U << 15) | (1U << 4) | (id2 & 15U), false) ||
        qsave(base+0x30, (1U << 23) | (2U << 12) | 32U, false) ||
        qsave(base+0x20, pa | asid, true) || qsave(base+0x28, asid, true) ||
        qsave(base+0x38, 0x44, false) || qsave(base+0x3c, 0, false)) goto fail;
    qup.step++;
    if (qsync() || qw(base, 0x27) || qr64(base+0x20) != (pa | asid) ||
        (qr(base+0x58) & QUP_FSR_FAULT) || qr(0) != qup.control || qr(smr) ||
        qr(route) != qup.old_route || qconflict(cb)) goto fail;
    qup.step++;
#ifdef Q8B_PREFLIGHT
    TRACE("CB%u fsr=%x faults=%x\n",cb,qr(base+0x58),qr(base+0x58) & QUP_FSR_FAULT);
    /* Exercise only a previously unassigned bank. Never install a route. */
    TRACE("preflight passed before SMR/S2CR, rolling back\n");
    return q8b_smmu_unmap();
#else
    if (stage == 1) return q8b_smmu_unmap();
    if (qup.slot >= QUP_WRITE_SLOTS) goto fail;
    qup.route = true;
    if (qw(route, cb)) goto fail;
    if (stage == 2) return q8b_smmu_unmap();
    if (qr(smr) || qconflict(cb) || qr(0) != qup.control) goto fail;
    qup.publish = true;
    if (qw(smr, QUP_VALID | QUP_SID) || qr(route) != cb ||
        qr(0) != qup.control || (qr(base+0x58) & QUP_FSR_FAULT)) goto fail;
    /* Recheck other slots after publication. An overlapping stream or
     * second mapping to our bank must not receive a DMA descriptor. */
    for (unsigned i = 0; i < qup.routes; ++i) {
        if (i == qup.slot) continue;
        uint32_t m = qr(QUP_SMR(i));
        if ((m & QUP_VALID) && (!((m ^ QUP_SID) & ~(m >> 16) & 0x7fffU) ||
                (qr(QUP_ROUTE(i)) & 0x300ffU) == cb)) goto fail;
    }
    TRACE("route published sid=%x slot=%u cb=%u\n",QUP_SID,qup.slot,cb);
    *pool_va = va + 3*QUP_PAGE;
    *iova = QUP_IOVA;
    qup.ttbr = pa | asid;
    __atomic_store_n(&qup.ready, true, __ATOMIC_RELEASE);
    qup.step++;
    return 0;
#endif
fail:
    return q8b_smmu_unmap() ? -2 : -1;
}

int q8b_smmu_map(uintptr_t *pool_va, uint32_t *iova) {
    return map_stage(pool_va,iova,3);
}

#ifdef Q8B_LAB_OFFLINE
int q8b_lab_route(unsigned stage) {
    uintptr_t va;
    uint32_t bus, id2;
    if (stage < 1 || stage > 3 || lab_ids(&id2)) return -1;
    int rc = map_stage(&va,&bus,stage);
    if (!rc && stage == 3) rc = q8b_smmu_unmap();
    return rc;
}
#endif

/* Constant-time checks around each DMA frame. The full route scan
 * belongs to publication and rollback, never the interrupt handler. */
int q8b_smmu_valid(void) {
    return __atomic_load_n(&qup.ready, __ATOMIC_ACQUIRE) && !qup.poison &&
        qr(0) == qup.control && qr(QUP_SMR(qup.slot)) == (QUP_VALID | QUP_SID) &&
        qr(QUP_ROUTE(qup.slot)) == qup.cb && qr(qup.base) == 0x27 &&
        qr64(qup.base+0x20) == qup.ttbr && !(qr(qup.base+0x58) & QUP_FSR_FAULT);
}

int q8b_smmu_status(char *buf, unsigned size) {
    if (!buf || !size) return 0;
    bool ready = __atomic_load_n(&qup.ready, __ATOMIC_ACQUIRE);
    uint32_t raw = ready ? qr(qup.base+0x58) : 0;
    return snprintf(buf, size, "smmu_step=%u mapped=%u cb=%u smr=%u iova=%x fsr=%x faults=%x pinned=%u poison=%u mismatch=%x/%llx/%llx\n",
        qup.step, (unsigned)ready, qup.cb, qup.slot, ready ? QUP_IOVA : 0,
        raw, raw & QUP_FSR_FAULT, (unsigned)qup.held, (unsigned)qup.poison,
        mismatch.offset,(unsigned long long)mismatch.expected,(unsigned long long)mismatch.actual);
}
#endif /* QUP_READ_ONLY */
