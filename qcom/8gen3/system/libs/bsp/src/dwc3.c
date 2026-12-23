/* QCOM8GEN3 USB-C DWC3 host handoff. Register definitions follow the Synopsys
 * DWC3 programming interface. GCC, PHY calibration, CC/VBUS negotiation and
 * SuperSpeed orientation are inherited from UEFI; do not reset the PHYs or
 * change the USB/DP lane mux during the host takeover. */
#include <stdint.h>
#include <unistd.h>
#include <ewoksys/mmio.h>
#include <ewoksys/kernel_tic.h>
#include <ewoksys/klog.h>
#include <bsp/dwc3.h>
#ifdef GK_RVN_HS2
#ifdef GK_RVN_QMP
#include <bsp/qmp-usb-sc8280xp.h>
#endif
#include <ewoksys/sys.h>
#include <ewoksys/syscall.h>
#include <string.h>
#include <stdio.h>
#endif

#define DWC3_GCTL             0xc110u
#define DWC3_GSNPSID          0xc120u
#define DWC3_GUSB2PHYCFG      0xc200u
#define DWC3_GUSB3PIPECTL     0xc2c0u
#define DWC3_DCTL             0xc704u
#define DWC3_DSTS             0xc70cu
#define GCTL_CORESOFTRESET    (1u << 11)
#define GCTL_PRTCAP_MASK      (3u << 12)
#define GCTL_PRTCAP_HOST      (1u << 12)
#define GUSB2PHYCFG_SUSPHY    (1u << 6)
#define GUSB3PIPECTL_SUSPHY   (1u << 17)
#define DCTL_RUN_STOP         (1u << 31)
#define DSTS_DEVCTRLHLT       (1u << 22)

#ifdef GK_RVN_HS2
/* The kernel uses this exact fallback when firmware did not supply a
 * model. Do not opt another board in on the fallback string alone. */
static const char *mp_board_source(void) {
    sys_info_t info;
    if (sys_get_sys_info(&info) != 0)
        return NULL;
    if (!strcmp(info.machine, "radxa-dragon-qcom8gen3")) {
        static const char expected[] = "gaokun3-usb-mp-v1\n";
        char value[sizeof(expected)]; /* read one extra byte to reject suffixes */
        FILE *file = fopen("/etc/gaokun3-usb", "r");
        if (!file)
            return NULL;
        size_t n = fread(value, 1, sizeof(value), file);
        fclose(file);
        return n == sizeof(expected) - 1 && !memcmp(value, expected, n) ? "marker" : NULL;
    }
    for (unsigned i = 0; i < sizeof(info.machine) && info.machine[i]; ++i) {
        char c = info.machine[i];
        if (c >= 'A' && c <= 'Z')
            info.machine[i] = c + 'a' - 'A';
    }
    info.machine[sizeof(info.machine)-1] = 0;
    if (strstr(info.machine, "gaokun3") || strstr(info.machine, "matebook e go") ||
            !strcmp(info.machine, "sc8280xp-huawei-matebookego"))
        return "model";
    return NULL;
}

/* Linux sc8280xp-huawei-gaokun3.dts enables usb_2_hsphy0..3;
 * drivers/usb/dwc3/core.h defines GUSB2PHYCFG(n) at 0xc200 + 4*n.
 * No PM driver resumes this fixed host. Keep its HS interfaces awake
 * after the standard xHCI reset, before the first enumeration. Do not
 * run the DRD role-change path, reset a PHY or touch SS, clocks or VBUS.
 * SUSPHY indicates permission to suspend, not a measured power state. */
void dwc3_mp_prepare(ewokos_addr_t base, unsigned ports, dwc3_mp_state_t *s) {
    *s = (dwc3_mp_state_t){ .stage = "board-skip", .source = mp_board_source() };
    if (!s->source)
        return;
    s->stage = "layout-skip";
    if (ports != 6)
        return;
    unsigned ip = get32(base + DWC3_GSNPSID) >> 16;
    s->stage = "id-skip";
    if (ip != 0x5533u && ip != 0x3331u && ip != 0x3332u)
        return;
    uint32_t gctl = get32(base + DWC3_GCTL);
    s->stage = "role-skip";
    if ((gctl & (GCTL_PRTCAP_MASK | GCTL_CORESOFTRESET)) != GCTL_PRTCAP_HOST)
        return;
    for (unsigned i = 0; i < 4; ++i) {
        ewokos_addr_t addr = base + DWC3_GUSB2PHYCFG + 4u * i;
        uint32_t cfg = get32(addr);
        if (!cfg || (cfg & (1u << 31))) { /* inaccessible or PHYSOFTRST */
            s->skipped |= 1u << i;
            continue;
        }
        if (cfg & GUSB2PHYCFG_SUSPHY) {
            s->before |= 1u << i;
            put32(addr, cfg & ~GUSB2PHYCFG_SUSPHY);
            if (get32(addr) & GUSB2PHYCFG_SUSPHY)
                s->after |= 1u << i;
        }
    }
    s->stage = s->after ? "write-failed" : s->skipped ? "partial" : "ready";
    slog("dwc3[0]: mp=%s susphy=%x->%x skip=%x\n",
            s->stage, s->before, s->after, s->skipped);
}

/* SC8280XP GCC only. One page per register group; reserve three 64 KiB
 * VA slots after the xHCI BARs to match each PA's low bits. No accesses to
 * the independently powered femto PHYs, QSCRATCH, PMIC or Type-C clocks.
 * See Linux gcc-sc8280xp.c (usb2_hs[0-3]_clkref_clk and QUSB2PHY_HS*_MP_BCR),
 * clk-branch.h (CLK_OFF/ENABLE), gdsc.c (PWR_ON_MASK). */
#define MP_GCC_VA       0x50030000ULL
#define MP_GCC_WINDOW   0x10000u
#define MP_BCR(i)       (MP_GCC_VA + 0x2008u + 4u * (i))
#define MP_REF(i)       (MP_GCC_VA + MP_GCC_WINDOW + 0xc044u + 4u * (i))
#define MP_BLOCK        (MP_GCC_VA + 2 * MP_GCC_WINDOW + 0xb000u)
#define MP_CLK_OFF      (1u << 31)
#define MP_CLK_ENABLE   1u
#define MP_PWR_ON       (1u << 31)
static unsigned mp_gcc_mapped;

static int mp_map_gcc(void) {
    static const unsigned phys[] = {0x00112008, 0x0018c044, 0x001ab004};
    sys_info_t info;
    if (sys_get_sys_info(&info) != 0)
        return -1;
    unsigned page = info.page_size;
    if (page != 4096 && page != 16384 && page != 65536)
        return -1;
    for (unsigned i = 0; i < 3; ++i) {
        if (mp_gcc_mapped & (1u << i))
            continue;
        unsigned pa = phys[i] & ~(page - 1u);
        ewokos_addr_t va = MP_GCC_VA + i * MP_GCC_WINDOW + (pa & 0xffffu);
        if (syscall3(SYS_MEM_MAP, va, pa, page) != va)
            return -1;
        mp_gcc_mapped |= 1u << i;
    }
    return 0;
}

static int mp_running(uint32_t cbcr) {
    return (cbcr & (MP_CLK_OFF | MP_CLK_ENABLE)) == MP_CLK_ENABLE;
}

/* Once during takeover only. Never change an active port's clock, cycle
 * a vote or assert/deassert a reset. Four HS clock indices are not xHCI
 * root numbers: the entire MP block must be idle before adding a vote. */
void dwc3_mp_refclk(dwc3_mp_state_t *s, int ports_idle) {
    if (!s->source || !s->stage || strcmp(s->stage, "ready"))
        return;
    s->clock_stage = "map-failed";
    if (mp_map_gcc())
        return;
    s->gdsc = get32(MP_BLOCK + 4);
    s->master = get32(MP_BLOCK + 0x10);
    s->utmi = get32(MP_BLOCK + 0x1c);
    int running = s->gdsc != ~0u && (s->gdsc & MP_PWR_ON) &&
            mp_running(s->master) && mp_running(s->utmi);
    for (unsigned i = 0; i < 4; ++i) {
        unsigned bit = 1u << i;
        uint32_t bcr = get32(MP_BCR(i)), ref = get32(MP_REF(i));
        s->ref_before[i] = s->ref_after[i] = ref;
        if (bcr == ~0u || ref == ~0u) {
            s->invalid |= bit;
            continue;
        }
        if (bcr & 1u) {
            s->reset |= bit;
            continue;
        }
        if (!running || !ports_idle ||
                (ref & (MP_CLK_OFF | MP_CLK_ENABLE)) != MP_CLK_OFF)
            continue;
        s->requested |= bit;
        put32(MP_REF(i), ref | MP_CLK_ENABLE);
        for (unsigned retry = 0; retry < 20; ++retry) {
            s->ref_after[i] = get32(MP_REF(i));
            if (mp_running(s->ref_after[i]))
                break;
            usleep(10);
        }
        if (!mp_running(s->ref_after[i]))
            s->failed |= bit;
    }
    s->clock_stage = !running ? "mp-gated" : !ports_idle ? "busy" :
            s->failed ? "timeout" : s->invalid || s->reset ? "partial" :
            s->requested ? "enabled" : "unchanged";
}

#endif
int dwc3_host_prepare(int id, ewokos_addr_t base) {
    uint32_t snpsid = get32(base + DWC3_GSNPSID);
    uint32_t ip = snpsid >> 16;
    uint32_t gctl;

    if (ip != 0x5533u && ip != 0x3331u && ip != 0x3332u) {
        slog("dwc3[%d]: invalid core id=%08x base=%llx\n", id, snpsid,
                (unsigned long long)base);
        return -1;
    }
    gctl = get32(base + DWC3_GCTL);
    slog("dwc3[%d]: base=%llx id=%08x gctl=%08x role=%u\n", id,
            (unsigned long long)base, snpsid, gctl,
            (gctl & GCTL_PRTCAP_MASK) >> 12);

    if ((gctl & GCTL_PRTCAP_MASK) != GCTL_PRTCAP_HOST) {
        /* Stop firmware gadget DMA before switching the DRD core. */
        uint32_t dctl = get32(base + DWC3_DCTL);
        if (dctl & DCTL_RUN_STOP) {
            uint64_t deadline = kernel_tic_ms(0) + 500;
            put32(base + DWC3_DCTL, dctl & ~DCTL_RUN_STOP);
            while ((get32(base + DWC3_DSTS) & DSTS_DEVCTRLHLT) == 0) {
                if (kernel_tic_ms(0) > deadline) {
                    slog("dwc3[%d]: device halt timeout dsts=%08x\n", id,
                            get32(base + DWC3_DSTS));
                    return -1;
                }
                usleep(100);
            }
        }

        /* Synchronize the DRD core's internal clocks across the role change.
         * This resets the controller only; PHY calibration stays intact. */
        put32(base + DWC3_GCTL, gctl | GCTL_CORESOFTRESET);
        (void)get32(base + DWC3_GCTL);
        usleep(100000);
        gctl &= ~GCTL_CORESOFTRESET;
        put32(base + DWC3_GCTL, gctl);
    }

    /* SUSPHY must be clear while changing PRTCAPDIR. Wake the two PHY
     * interfaces even when UEFI left the core in host mode but suspended. */
    put32(base + DWC3_GUSB2PHYCFG,
            get32(base + DWC3_GUSB2PHYCFG) & ~GUSB2PHYCFG_SUSPHY);
    put32(base + DWC3_GUSB3PIPECTL,
            get32(base + DWC3_GUSB3PIPECTL) & ~GUSB3PIPECTL_SUSPHY);
    put32(base + DWC3_GCTL,
            (gctl & ~GCTL_PRTCAP_MASK) | GCTL_PRTCAP_HOST);
    gctl = get32(base + DWC3_GCTL);
    if ((gctl & GCTL_PRTCAP_MASK) != GCTL_PRTCAP_HOST) {
        slog("dwc3[%d]: host mode not latched gctl=%08x\n", id, gctl);
        return -1;
    }
    slog("dwc3[%d]: host ready usb2phy=%08x usb3pipe=%08x\n", id,
            get32(base + DWC3_GUSB2PHYCFG),
            get32(base + DWC3_GUSB3PIPECTL));
    return 0;
}
#ifdef GK_RVN_HS2

/* Explicit, gated access to SC8280XP usb_2_hsphy2 (DT
 * phy@88e9000, qcom,usb-snps-hs-5nm-phy). GCC cannot prove that the
 * analog rails are live. No PHY access on scan or status reads.
 * The 0x400-byte device shares a page with other PHYs on 16/64K kernels:
 * the fixed register list below is the entire access surface. */
#define HS2_PA 0x088e9000u
#define HS2_VA 0x50069000ULL
#define HS2_ARM_MS 60000u
enum hs2_reg { HS_UTMI0, HS_UTMI1, HS_UTMI5, HS_CMN0, HS_CMN1, HS_CMN2,
               HS_CTRL1, HS_CTRL2, HS_CFG0, HS_REF };
static const uint8_t hs2_off[] = {0x3c,0x40,0x50,0x54,0x58,0x5c,0x60,0x64,0x94,0xa0};
static int hs2_mapped;

static int hs2_map(void) {
    if (hs2_mapped)
        return 1;
    sys_info_t info;
    if (sys_get_sys_info(&info))
        return 0;
    unsigned page = info.page_size;
    if (page != 4096 && page != 16384 && page != 65536)
        return 0;
    ewokos_addr_t mask = ~(ewokos_addr_t)(page - 1);
    ewokos_addr_t va = HS2_VA & mask;
    hs2_mapped = syscall3(SYS_MEM_MAP, va, HS2_PA & mask, page) == va;
    return hs2_mapped;
}

static const char *hs2_guard(ewokos_addr_t base, int (*idle)(void)) {
    uint32_t power = get32(MP_BLOCK + 4);
    if (power == ~0u || !(power & MP_PWR_ON) || !mp_running(get32(MP_BLOCK + 0x10)) ||
            !mp_running(get32(MP_BLOCK + 0x1c)) || !mp_running(get32(MP_REF(2))) ||
            get32(MP_BCR(2)) != 0)
        return "clock-or-reset";
    if (!idle())
        return "mp-busy";
    uint32_t role = get32(base + DWC3_GCTL);
    uint32_t cfg = get32(base + DWC3_GUSB2PHYCFG + 8);
    if ((role & (GCTL_PRTCAP_MASK | GCTL_CORESOFTRESET)) != GCTL_PRTCAP_HOST ||
            !cfg || (cfg & ((1u << 31) | GUSB2PHYCFG_SUSPHY)))
        return "core-not-ready";
    return NULL;
}

static void hs2_read(uint32_t *r) {
    for (unsigned i = 0; i < sizeof(hs2_off); ++i)
        r[i] = get32(HS2_VA + hs2_off[i]);
}

/* Gaokun3 can mirror each byte across all four lanes of a 32-bit read.
 * Keep the raw words for comparison and logging. Zero fits both formats,
 * but any mixed nonzero formats or all-ones bus reads are suspect. */
enum hs2_format { HS2_INVALID, HS2_ZERO, HS2_BYTE, HS2_MIRRORED };
static enum hs2_format hs2_format_of(const uint32_t *r) {
    enum hs2_format format = HS2_ZERO;
    for (unsigned i = 0; i < sizeof(hs2_off); ++i) {
        if (!r[i]) continue;
        enum hs2_format next = HS2_BYTE;
        if (r[i] > 0xffu) {
            if (r[i] == ~0u || r[i] != (r[i] & 0xffu) * 0x01010101u)
                return HS2_INVALID;
            next = HS2_MIRRORED;
        }
        if (format != HS2_ZERO && format != next) return HS2_INVALID;
        format = next;
    }
    return format;
}

static unsigned hs2_forced_suspend(const uint32_t *r) {
    return (r[HS_CTRL2] & 0x0c) == 0x08;
}

/* Require evidence of a configured 5nm PHY before releasing an explicit
 * suspend override. Linux phy-qcom-snps-femto-v2.c, qcom_snps_hsphy_init.
 * Never program POR, SIDDQ, clocks, VBUS, regulator or analog tuning. */
static const char *hs2_reason(const uint32_t *r) {
    enum hs2_format format = hs2_format_of(r);
    if (format == HS2_INVALID) return "invalid-register";
    if (format == HS2_ZERO) return "zero-registers";
    if (r[HS_UTMI5] & 2) return "por";
    if (r[HS_CMN0] & 4) return "siddq";
    if (r[HS_CFG0] & 1) return "datapath-override";
    if ((r[HS_CMN0] & 0x70) || !(r[HS_CMN1] & 0x20) || !(r[HS_REF] & 2))
        return "pll-config";
    if (!(r[HS_CMN2] & 1)) return "regulator-config";
    if (!(r[HS_CMN1] & 0x10) || !(r[HS_CTRL1] & 1)) return "vbus-config";
    if (!hs2_forced_suspend(r)) return "no-forced-suspend";
    /* Read lane replication does not establish the write semantics. */
    if (format == HS2_MIRRORED) return "mirrored-read-only";
    return NULL;
}

static int hs2_update(dwc3_hs2_t *h, unsigned i, unsigned mask, unsigned value) {
    ewokos_addr_t addr = HS2_VA + hs2_off[i];
    uint32_t old = get32(addr);
    if (old != h->after[i]) {
        h->after[i] = old;
        return -1;
    }
    uint32_t next = (old & ~mask) | (value & mask);
    if (next != old) {
        ++h->writes;
        put32(addr, next);
        h->after[i] = get32(addr);
        if (h->after[i] != next)
            return -1;
    }
    return 0;
}

void dwc3_hs2_command(dwc3_mp_state_t *mp, ewokos_addr_t base,
        int (*idle)(void), int recover) {
    dwc3_hs2_t *h = &mp->hs2;
    uint64_t armed = h->armed_ms;
    h->armed_ms = 0;
    if (h->writes) {
        h->cached = 1; /* Keep pre-write snapshot until the next handoff. */
        return;
    }
    if (!recover)
        memset(h, 0, sizeof(*h));
    else
        h->cached = h->sampled; /* guard failure may leave only prior data */
    if (!mp->source || !mp->stage || strcmp(mp->stage,"ready") ||
            mp_gcc_mapped != 7 || !mp->clock_stage || mp->failed || mp->invalid || mp->reset) {
        h->result = "not-eligible";
        return;
    }
    uint64_t now = kernel_tic_ms(0);
    if (recover && (!armed || now - armed > HS2_ARM_MS)) {
        h->result = "probe-required";
        return;
    }
    h->result = hs2_guard(base, idle);
    if (h->result) return;
    if (!hs2_map()) {
        h->result = "map-failed";
        return;
    }
    h->result = hs2_guard(base, idle);
    if (h->result) return;
    if (!recover)
        hs2_read(h->before);
    hs2_read(h->after);
    h->sampled = 1;
    h->cached = 0;
    if (memcmp(h->before, h->after, sizeof(h->before))) {
        h->result = "changed";
        return;
    }
    h->result = hs2_reason(h->after);
    if (h->result) return;
    if (!recover) {
        h->armed_ms = now;
        h->result = now ? "forced-suspend" : "timer-unavailable";
        return;
    }
    h->result = hs2_guard(base, idle);
    if (h->result) return;
    /* Set SLEEPM, release SUSPEND_N to the controller, then relinquish
     * common control. A single CTRL2 RMW avoids forcing either level. */
    int fail = hs2_update(h, HS_UTMI0, 1, 1) ||
               hs2_update(h, HS_CTRL2, 0x0c, 4) ||
               hs2_update(h, HS_CFG0, 2, 0);
    h->result = fail ? "write-unconfirmed" : "override-released";
}

int dwc3_hs2_report(const dwc3_hs2_t *h, char *buf, int size) {
    if (!buf || size <= 0) return 0;
    const char *reason = h->result ? h->result : "not-probed";
    unsigned expired = h->armed_ms && kernel_tic_ms(0) - h->armed_ms > HS2_ARM_MS;
    if (expired) reason = "expired";
    unsigned armed = h->armed_ms && !expired;
    const char *outcome = armed ? "armed" :
            !strcmp(reason, "override-released") ? "success" :
            !strcmp(reason, "map-failed") || !strcmp(reason, "write-unconfirmed") ||
            !strcmp(reason, "invalid-register") || !strcmp(reason, "zero-registers") ?
            "failed" : "skipped";
    int n = snprintf(buf, size, "hs2=%s outcome=%s armed=%u writes=%u cached=%u\n",
            reason, outcome, armed, h->writes, h->cached);
    if (n < 0) { *buf = 0; return 0; }
    if (n >= size) return size - 1;
    if (!h->sampled) return n;
    enum hs2_format format = hs2_format_of(h->after);
    if (format == HS2_BYTE || format == HS2_MIRRORED) {
        int len = snprintf(buf + n, size - n,
                "format=%s siddq=%u forced_suspend=%u\n",
                format == HS2_MIRRORED ? "mirrored" : "byte",
                (h->after[HS_CMN0] >> 2) & 1u, hs2_forced_suspend(h->after));
        if (len < 0) { buf[n] = 0; return n; }
        if (len >= size - n) return size - 1;
        n += len;
    }
    for (unsigned i = 0; i < 2; ++i) {
        const uint32_t *r = i ? h->after : h->before;
        int len = snprintf(buf + n, size - n,
                "%s utmi0=%x utmi1=%x utmi5=%x cmn0=%x cmn1=%x cmn2=%x ctrl1=%x ctrl2=%x cfg0=%x ref=%x\n",
                i ? "after" : "before", r[0],r[1],r[2],r[3],r[4],r[5],r[6],r[7],r[8],r[9]);
        if (len < 0) { buf[n] = 0; return n; }
        if (len >= size - n) return size - 1;
        n += len;
    }
    return n;
}

/* Gaokun3 only. Firmware supplies are inherited. The CMD DB fingerprint is
 * a board guard, not a substitute for power validation. The RAMFS switch is
 * sampled once before the USB root is mounted. Never issue VFS calls while
 * serving the later IPC request under usb_lock. */
#include <qcom8gen3_platform.h>
#include <bsp/hs2_resources.h>
#define HS2_DB_VA 0x50070000UL
static uint32_t hs2_db_read(uintptr_t address) { return get32(address); }

int dwc3_hs2_reset_gate(void) {
    static const char gate[] = "gaokun3-hs2-reset-v1\n";
    char buf[sizeof gate];
    FILE *f = fopen("/etc/gaokun3-hs2-reset", "r");
    if (!f) return 0;
    size_t n = fread(buf, 1, sizeof buf, f);
    fclose(f);
    if (n != sizeof gate - 1 || memcmp(buf, gate, n)) return 0;
    sys_info_t info;
    qcom8gen3_platform_data_t pd;
    if (sys_get_sys_info(&info) || strcmp(info.machine, "radxa-dragon-qcom8gen3"))
        return 0;
    memcpy(&pd, info.platform_data, sizeof pd);
    if (pd.fb.width != 1600 || pd.fb.height != 2560) return 0;
    return syscall3(SYS_MEM_MAP, HS2_DB_VA, 0x80860000UL, HS2_DB_SIZE) == HS2_DB_VA &&
        hs2_exact_resources(HS2_DB_VA, hs2_db_read);
}

static int hs2_signature(ewokos_addr_t base, int (*idle)(void)) {
    return mp_gcc_mapped == 7 && get32(MP_BLOCK + 4) == 0xf822f000u &&
        get32(MP_BCR(2)) == 0 && get32(MP_REF(2)) == 1 &&
        get32(MP_BLOCK + 0x10) == 0x221 && get32(MP_BLOCK + 0x18) == 1 &&
        get32(MP_BLOCK + 0x1c) == 1 && get32(MP_BLOCK + 0x24) == 0x105 &&
        get32(MP_BLOCK + 0x3c) == 1 && !get32(MP_BLOCK + 0x50) &&
        get32(MP_BLOCK + 0x84) == 1 && get32(MP_BLOCK + 0x88) == 1 &&
        get32(base + DWC3_GSNPSID) == 0x33313130 &&
        get32(base + DWC3_GCTL) == 0x101005 &&
        get32(base + DWC3_GUSB2PHYCFG + 8) == 0x102500 && idle();
}

static uint32_t hs2_mirror(unsigned byte) { return byte * 0x01010101u; }

/* gcc-sc8280xp.c: GCC_QUSB2PHY_HS2_MP_BCR 0x12010 bit 0 only.
 * Always try to deassert, even if assertion readback did not match.
 * No accesses to the PHY window during reset. */
static int hs2_pulse(dwc3_hs2_reset_t *s) {
    uint32_t old = get32(MP_BCR(2));
    if (old) return 0;
    put32(MP_BCR(2), old | 1u);
    uint32_t asserted = get32(MP_BCR(2));
    s->bcr = 1;
    usleep(120);
    put32(MP_BCR(2), old);
    if (get32(MP_BCR(2))) return 0;
    s->bcr = 2;
    return asserted == 1;
}

#ifdef GK_RVN_MP7
/* QCOM06A1 MP2 only. Keep the legacy probe's ten-register whitelist
 * unchanged. Extra fields are accessed exclusively by the halted HC0. */
#define DWC3_GUCTL 0xc12cu
#define MP_GUCTL_BIT (1u << 17)
enum { HS_X0 = sizeof hs2_off, HS_X1, HS_X2, HS_X3, HS_80, HS_84, HS_COUNT };
static const uint8_t mp7_extra[] = {0x6c,0x70,0x74,0x78,0x80,0x84};
_Static_assert(HS_COUNT == sizeof(((dwc3_hs2_reset_t *)0)->final)/sizeof(uint32_t),
        "MP2 register snapshot");
static unsigned hs2_offset(unsigned i) {
    return i < HS_X0 ? hs2_off[i] : mp7_extra[i-HS_X0];
}

static int mp7_sample(uint32_t *r) {
    hs2_read(r);
    for (unsigned i = HS_X0; i < HS_COUNT; i++) {
        uint32_t v = get32(HS2_VA + hs2_offset(i));
        if (v == ~0u || v != hs2_mirror(v & 255)) return 0;
        r[i] = v;
    }
    return 1;
}

/* MP2 PHY defaults precede board calibration. Keep suspend select and
 * suspend release separate. */
#define MP2_X0_DEFAULT 0x63
static const struct hs2_change { uint8_t reg, mask, value; } hs2_sequence[] = {
    {HS_CFG0,2,2}, {HS_UTMI5,2,2}, {HS_CMN0,0x70,0}, {HS_CMN1,0x20,0x20},
    {HS_REF,3,2}, {HS_CMN1,0x10,0x10}, {HS_CTRL1,1,1},
    {HS_X0,255,MP2_X0_DEFAULT}, {HS_X1,255,0xc8}, {HS_X2,255,0x17}, {HS_X3,255,3},
#if GK_RVN_PHYC8
    /* Gaokun3 DSDT SHA256
     * 1b5dc1e7bd461afdb2afbb3810f31f324a037584c1deaf18aaea3d7dd2dd4cbb.
     * USB2.PHYC has just one selector-0 record in the MP2 window:
     * 0x088e906c = 0x67. Apply it after all four generic defaults,
     * matching QcXhciFilter8280's board override order. No AML execution. */
    {HS_X0,255,0x67},
#endif
    {HS_CMN2,1,1}, {HS_UTMI5,1,0}, {HS_84,0x10,0}, {HS_84,0x40,0},
    {HS_CMN0,3,0}, {HS_80,255,0}, {HS_CTRL2,8,8}, {HS_CTRL2,4,4},
    {HS_UTMI0,1,1}, {HS_CMN0,4,0}, {HS_UTMI5,2,0}, {HS_CTRL2,8,0}, {HS_CFG0,2,0}
};
#else
#define hs2_offset(i) hs2_off[i]
/* Linux qcom_snps_hsphy_init for qcom,usb-snps-hs-5nm-phy, without
 * analog overrides. REFCLK_SEL_DEFAULT is the Linux mask (bit 1). */
static const struct hs2_change { uint8_t reg, mask, value; } hs2_sequence[] = {
    {HS_CFG0,2,2}, {HS_UTMI5,2,2}, {HS_CMN0,0x70,0}, {HS_CMN1,0x20,0x20},
    {HS_REF,2,2}, {HS_CMN1,0x10,0x10}, {HS_CTRL1,1,1}, {HS_CMN2,1,1},
    {HS_CTRL2,12,12}, {HS_UTMI0,1,1}, {HS_CMN0,4,0}, {HS_UTMI5,2,0},
    {HS_CTRL2,8,0}, {HS_CFG0,2,0}
};

#endif

static int hs2_apply(dwc3_hs2_reset_t *s, const struct hs2_change *op) {
    unsigned i = op->reg;
    ewokos_addr_t a = HS2_VA + hs2_offset(i);
    uint32_t before = get32(a);
    if (before != s->final[i] || before == ~0u || before != hs2_mirror(before & 255))
        return 0;
    uint32_t value = (before & ~op->mask) | (op->value & op->mask);
    put32(a, value);
    s->writes++;
    s->final[i] = get32(a);
    return s->final[i] == hs2_mirror(value & 255);
}

static void hs2_release(dwc3_hs2_reset_t *s) {
    /* Never reassert reset or SIDDQ. Only release temporary controls
     * on verified mirrored registers after the BCR pulse. */
    s->release = 1;
    unsigned count = sizeof hs2_sequence / sizeof hs2_sequence[0];
    for (unsigned i = count - 3; i < count; i++) {
        const struct hs2_change *op = &hs2_sequence[i];
        if ((s->final[op->reg] & op->mask) && !hs2_apply(s, op))
            s->release = 2;
    }
}

#ifdef GK_RVN_MP7
/* Undo only the extra masked changes. Never write through an unreadable
 * register or overwrite another owner's changes. Do not reassert SIDDQ. */
static void mp7_unwind(dwc3_hs2_reset_t *s) {
    unsigned seen = 0;
    for (unsigned n = s->step; n; n--) {
        const struct hs2_change *op = &hs2_sequence[n-1];
        unsigned i = op->reg;
        if (i < HS_X0 && !(i == HS_CMN0 && op->mask == 3) &&
                !(i == HS_UTMI5 && op->mask == 1) && i != HS_REF) continue;
        /* Repeated writes (including X0 default then board override)
         * restore the post-BCR snapshot once, never a transient default. */
        if (seen & (1u << i)) continue;
        seen |= 1u << i;
        uint8_t mask = i == HS_84 ? 0x50 : op->mask;
        if (s->final[i] == ~0u || s->final[i] != hs2_mirror(s->final[i] & 255)) {
            s->restore_failed |= 1u << i;
            continue;
        }
        if ((s->final[i] ^ s->post[i]) & mask) {
            struct hs2_change restore = {i, mask, s->post[i] & mask};
            if (hs2_apply(s, &restore)) s->restored |= 1u << i;
            else s->restore_failed |= 1u << i;
        }
    }
    hs2_release(s);
}

/* Optional MP setting, once after HCRST. Keep the verified baseline
 * controller usable if this register is absent or the bit is sticky. */
static void mp7_guctl(dwc3_hs2_reset_t *s, ewokos_addr_t base) {
    ewokos_addr_t a = base + DWC3_GUCTL;
    uint32_t old = get32(a);
    s->guctl_before = old;
    s->guctl_after = get32(a);
    s->guctl_result = "invalid";
    if (!old || (old | MP_GUCTL_BIT) == ~0u || old != s->guctl_after) return;
    if (old & MP_GUCTL_BIT) {
        s->guctl_result = "existing";
        return;
    }
    put32(a, old | MP_GUCTL_BIT);
    s->guctl_after = get32(a);
    if (s->guctl_after == (old | MP_GUCTL_BIT)) {
        s->guctl_result = "ok";
        return;
    }
    s->guctl_result = "unverified";
    uint32_t now = get32(a);
    if (!now || now == ~0u || now != get32(a)) return;
    if (now & MP_GUCTL_BIT) put32(a, now & ~MP_GUCTL_BIT);
    s->guctl_after = get32(a);
    if (s->guctl_after == (now & ~MP_GUCTL_BIT)) s->guctl_result = "reverted";
}
#endif

void dwc3_hs2_reset_once(dwc3_hs2_reset_t *s, ewokos_addr_t base,
        int (*idle)(void), int (*halt)(void)) {
    static const unsigned char expected[] = {1,0,0,0x8c,0x3b,0xc1,1,6,0,2};
    if (!s->reason || s->consumed) return;
    s->consumed = 1;
    s->reason = "busy";
    if (!hs2_signature(base, idle) || !hs2_exact_resources(HS2_DB_VA, hs2_db_read) ||
        !hs2_map() || !hs2_signature(base, idle)) return;
    s->reason = "handoff";
    for (unsigned n = 0; n < 2; n++) {
        hs2_read(s->final);
        for (unsigned i = 0; i < sizeof expected; i++)
            if (s->final[i] != hs2_mirror(expected[i])) return;
    }
    if (!hs2_signature(base, idle)) return;
    /* Caller resumes the unused MP host on all exits after halt.
     * Recheck ports and event history while stopped, before BCR. */
    s->reason = "halt";
    if (!halt()) return;
    s->halted = 1;
    s->reason = "halt-busy";
    if (!hs2_signature(base, idle)) return;
#ifdef GK_RVN_MP7
    s->reason = "mp7-preflight";
    if (!mp7_sample(s->post) ||
            memcmp(s->post, s->final, sizeof hs2_off * sizeof(uint32_t)) ||
            !mp7_sample(s->final) || memcmp(s->post, s->final, sizeof s->post) ||
            !hs2_signature(base, idle)) return;
#endif
    s->reason = "bcr";
    if (!hs2_pulse(s)) return;
    s->reason = "post-reset";
#ifdef GK_RVN_MP7
    if (!mp7_sample(s->post) || !mp7_sample(s->final)) return;
#else
    hs2_read(s->post);
    hs2_read(s->final);
#endif
    if (memcmp(s->post, s->final, sizeof s->post) ||
        hs2_format_of(s->post) != HS2_MIRRORED || (s->post[HS_CFG0] & 1u)) return;
    s->reason = "write";
    for (unsigned n = 0; n < sizeof hs2_sequence / sizeof hs2_sequence[0]; n++) {
        s->step = n + 1;
        const struct hs2_change *op = &hs2_sequence[n];
        int ok = hs2_apply(s, op);
#if GK_RVN_PHYC8
        /* During the forward sequence writes == step only after put32.
         * Preserve each immediate readback even if rollback follows. */
        if (op->reg == HS_X0 && s->writes == s->step) {
            if (op->value == MP2_X0_DEFAULT) s->x0_default = s->final[HS_X0];
            else s->x0_read = s->final[HS_X0];
        }
#endif
        if (!ok) {
#ifdef GK_RVN_MP7
            mp7_unwind(s);
#else
            hs2_release(s);
#endif
            return;
        }
    }
#ifdef GK_RVN_MP7
    uint32_t check[HS_COUNT];
    s->reason = "readback";
    if (!mp7_sample(check) || memcmp(check, s->final, sizeof check)) {
        mp7_unwind(s);
        return;
    }
    s->reason = "ok";
#else
    uint32_t check[10];
    hs2_read(check);
    s->reason = memcmp(check, s->final, sizeof check) ? "readback" : "ok";
#endif
}

/* HCRST can restore the suspend policy. Clear SUSPHY on the
 * same MP core, without touching clocks, role selection or PHY reset. */
int dwc3_mp_after_reset(dwc3_hs2_reset_t *s, ewokos_addr_t base) {
    if (get32(base + DWC3_GSNPSID) != 0x33313130 ||
            get32(base + DWC3_GCTL) != 0x101005) return 0;
    s->cfg2 = get32(base + DWC3_GUSB2PHYCFG + 8);
    if ((s->cfg2 & ~GUSB2PHYCFG_SUSPHY) != 0x102500) return 0;
    for (unsigned i = 0; i < 4; ++i) {
        ewokos_addr_t a = base + DWC3_GUSB2PHYCFG + i*4;
        uint32_t cfg = get32(a);
        if (!cfg || (cfg & (1u << 31))) return 0;
        if (cfg & GUSB2PHYCFG_SUSPHY) {
            s->susphy |= 1u << i;
            put32(a, cfg & ~GUSB2PHYCFG_SUSPHY);
            if (get32(a) != (cfg & ~GUSB2PHYCFG_SUSPHY)) return 0;
        }
    }
#ifdef GK_RVN_MP7
    if (get32(base + DWC3_GUSB2PHYCFG + 8) != 0x102500) return 0;
    mp7_guctl(s, base);
    return 1;
#else
    return get32(base + DWC3_GUSB2PHYCFG + 8) == 0x102500;
#endif
}

int dwc3_hs2_reset_report(const dwc3_hs2_reset_t *s, char *buf, int size) {
    if (!buf || size <= 0) return 0;
    int n = snprintf(buf, size, "hs2-reset=%s bcr=%u step=%u writes=%u release=%u\n"
        "hc0-order halt=%u run=%u\n"
        "hc0-hcrst=%s cmd=%x sts=%x cfg2=%x susphy=%x\n"
#ifdef GK_RVN_MP7
        "mp7 guctl=%s/%x/%x restored=%x failed=%x extra=%x/%x/%x/%x/%x/%x->%x/%x/%x/%x/%x/%x\n"
#endif
#if GK_RVN_PHYC8
        "phyc8 x0_default=%x x0_read=%x x0_final=%x\n"
#endif
        "reset-post=%x/%x/%x/%x/%x/%x/%x/%x/%x/%x\n"
        "reset-end=%x/%x/%x/%x/%x/%x/%x/%x/%x/%x\n",
        s->reason ? s->reason : "disabled", s->bcr, s->step, s->writes, s->release,
        s->halted, s->resumed,
        s->reset_stage ? s->reset_stage : "none", s->cmd, s->status, s->cfg2, s->susphy,
#ifdef GK_RVN_MP7
        s->guctl_result ? s->guctl_result : "skip", s->guctl_before, s->guctl_after, s->restored, s->restore_failed,
        s->post[10], s->post[11], s->post[12], s->post[13], s->post[14], s->post[15],
        s->final[10], s->final[11], s->final[12], s->final[13], s->final[14], s->final[15],
#endif
#if GK_RVN_PHYC8
        s->x0_default, s->x0_read, s->final[HS_X0],
#endif
        s->post[0], s->post[1], s->post[2], s->post[3], s->post[4],
        s->post[5], s->post[6], s->post[7], s->post[8], s->post[9],
        s->final[0], s->final[1], s->final[2], s->final[3], s->final[4],
        s->final[5], s->final[6], s->final[7], s->final[8], s->final[9]);
    return n < 0 ? 0 : n >= size ? size - 1 : n;
}

#ifdef GK_RVN_QMP
/* SC8280XP usb_2_qmpphy0/1 (DT phy@88ef000, phy@88f1000), both
 * qcom,sc8280xp-qmp-usb3-uni-phy. Offset tables come from Linux
 * phy-qcom-qmp-usb.c (qmp_usb_offsets_v5) and the QSERDES/PCS v5 headers.
 * This is an opt-in bring-up for the internal MP host only. */
#define QMP0_PA             0x088ef000ULL
#define QMP1_PA             0x088f1000ULL
#define QMP_SIZE            0x2000u
#define QMP_VA_BASE         0x50110000ULL
#define QMP_GCC_VA          0x50100000ULL
#define QMP_GCC_PA          0x00150000u
#define QMP_PCS_SW_RESET    0x200u
#define QMP_PCS_STATUS1     0x214u
#define QMP_PCS_POWER_DOWN  0x240u
#define QMP_PCS_START       0x244u
#define QMP_PCS_PHYSTATUS   (1u << 6)
#define QMP_PCS_SW_PWRDN    (1u << 0)
#define QMP_PCS_SW_RESET_BIT (1u << 0)
#define QMP_START_SERDES    (1u << 0)
#define QMP_START_PCS       (1u << 1)
#define QMP_GCC_BCR(i)      (QMP_GCC_VA + 0x18u + 4u * (i))
#define QMP_GCC_CLKREF0     (MP_GCC_VA + MP_GCC_WINDOW + 0xc03c)
#define QMP_GCC_CLKREF1     (MP_GCC_VA + MP_GCC_WINDOW + 0xc040)
#define QMP_GCC_AUX         (MP_BLOCK + 0x54)
#define QMP_GCC_COM_AUX     (MP_BLOCK + 0x58)
#define QMP_GCC_PIPE0       (MP_BLOCK + 0x5c)
#define QMP_GCC_PIPE1       (MP_BLOCK + 0x64)
#define QMP_GCC_PIPE0_SRC   (MP_BLOCK + 0x60)
#define QMP_GCC_PIPE1_SRC   (MP_BLOCK + 0x68)
#define QMP_GCC_GDSC        (MP_BLOCK + 4)

static struct { uint64_t pa; ewokos_addr_t va; } _qmp_pages[4];
static unsigned _qmp_page_count;
static unsigned _qmp_gcc_mapped;

static ewokos_addr_t qmp_map_page(uint64_t pa) {
    sys_info_t info;
    unsigned page;
    if (sys_get_sys_info(&info) != 0)
        return 0;
    page = info.page_size;
    if (page != 4096 && page != 16384 && page != 65536)
        return 0;
    uint64_t base = pa & ~(uint64_t)(page - 1);
    for (unsigned i = 0; i < _qmp_page_count; ++i) {
        if (_qmp_pages[i].pa == base)
            return _qmp_pages[i].va + (ewokos_addr_t)(pa - base);
    }
    if (_qmp_page_count == sizeof(_qmp_pages) / sizeof(_qmp_pages[0]))
        return 0;
    ewokos_addr_t va = QMP_VA_BASE + (ewokos_addr_t)_qmp_page_count * page;
    if (syscall3(SYS_MEM_MAP, va, (ewokos_addr_t)base, page) != va)
        return 0;
    _qmp_pages[_qmp_page_count].pa = base;
    _qmp_pages[_qmp_page_count].va = va;
    _qmp_page_count++;
    return va + (ewokos_addr_t)(pa - base);
}

static int qmp_map_regions(dwc3_qmp_t *q) {
    ewokos_addr_t a0 = qmp_map_page(QMP0_PA);
    ewokos_addr_t a0e = qmp_map_page(QMP0_PA + QMP_SIZE - 1);
    ewokos_addr_t a1 = qmp_map_page(QMP1_PA);
    ewokos_addr_t a1e = qmp_map_page(QMP1_PA + QMP_SIZE - 1);
    if (!a0 || !a0e || !a1 || !a1e)
        return -1;
    q->base[0] = a0;
    q->base[1] = a1;
    q->mapped = _qmp_page_count;
    return 0;
}

/* GCC reset page for GCC_USB3_UNIPHY_MP*_BCR (gcc-sc8280xp.c 0x50018..). */
static int qmp_map_gcc(void) {
    if (!_qmp_gcc_mapped) {
        sys_info_t info;
        unsigned page;
        if (sys_get_sys_info(&info) != 0)
            return -1;
        page = info.page_size;
        if (page != 4096 && page != 16384 && page != 65536)
            return -1;
        ewokos_addr_t va = QMP_GCC_VA & ~(ewokos_addr_t)(page - 1);
        ewokos_addr_t pa = QMP_GCC_PA & ~(ewokos_addr_t)(page - 1);
        if (syscall3(SYS_MEM_MAP, va, pa, page) != va)
            return -1;
        _qmp_gcc_mapped = 1;
    }
    return mp_gcc_mapped == 7 ? 0 : mp_map_gcc();
}

static int qmp_marker_ok(void) {
    static const char gate[] = "gaokun3-qmp-v1\n";
    char buf[sizeof gate];
    FILE *f = fopen("/etc/gaokun3-qmp", "r");
    if (!f)
        return 0;
    size_t n = fread(buf, 1, sizeof buf, f);
    fclose(f);
    return n == sizeof gate - 1 && !memcmp(buf, gate, n);
}

static int qmp_clk_on(ewokos_addr_t reg, int wait_halt) {
    uint32_t v = get32(reg);
    if (v == ~0u)
        return -1;
    if (!(v & MP_CLK_ENABLE)) {
        put32(reg, v | MP_CLK_ENABLE);
        v = get32(reg);
    }
    if (!wait_halt) {
        usleep(100);
        return 0;
    }
    for (unsigned i = 0; i < 100; ++i) {
        uint32_t n = get32(reg);
        if (n != ~0u && !(n & MP_CLK_OFF))
            return 0;
        usleep(200);
    }
    return -1;
}

/* The aux branch is a child of gcc_usb3_mp_phy_aux_clk_src. Linux's shared
 * RCG enable explicitly sets CMD_ROOT_EN; firmware may have parked it. The
 * parked parent is TCXO (source 0, divider 1), so enabling the root is safe
 * and does not change the source selection. */
static int qmp_aux_rcg_enable(void) {
    ewokos_addr_t cmd = MP_BLOCK + 0x6c;
    uint32_t v = get32(cmd);
    if (v == ~0u)
        return -1;
    if (!(v & (1u << 1))) {
        put32(cmd, v | (1u << 1));
        v = get32(cmd);
    }
    return (v & (1u << 1)) ? 0 : -1;
}

static int qmp_reset_line(unsigned i, int assert) {
    ewokos_addr_t reg = QMP_GCC_BCR(i);
    uint32_t old = get32(reg);
    if (old == ~0u)
        return -1;
    uint32_t value = assert ? (old | 1u) : (old & ~1u);
    put32(reg, value);
    return (get32(reg) & 1u) == (assert ? 1u : 0u) ? 0 : -1;
}

static int qmp_reset_phys(dwc3_qmp_t *q) {
    /* Linux usb3phy_reset_l order: phy_phy first, then phy. */
    for (unsigned i = 0; i < 2; ++i) {
        if (qmp_reset_line(2 + i, 1) || qmp_reset_line(i, 1)) {
            q->rst_fail |= 1u << (2 + i);
            return -1;
        }
    }
    usleep(120);
    for (unsigned i = 0; i < 2; ++i) {
        if (qmp_reset_line(2 + i, 0) || qmp_reset_line(i, 0)) {
            q->rst_fail |= 1u << i;
            return -1;
        }
    }
    return 0;
}

static void qmp_write_table(ewokos_addr_t base, const struct qmp_usb_reg *t,
        unsigned n) {
    for (unsigned i = 0; i < n; ++i)
        put32(base + t[i].off, t[i].val);
}

/* If firmware already started both PHYs, do not toggle their GCC resets.
 * Require the PCS start bits, a clear PHYSTATUS and a running pipe branch. */
static int qmp_already_up(dwc3_qmp_t *q) {
    for (unsigned i = 0; i < 2; ++i) {
        ewokos_addr_t b = q->base[i];
        uint32_t sr = get32(b + QMP_PCS_SW_RESET);
        uint32_t st = get32(b + QMP_PCS_START);
        uint32_t ps = get32(b + QMP_PCS_STATUS1);
        q->pcs_before[i] = sr;
        q->status[i] = ps;
        if (sr == ~0u || st == ~0u || ps == ~0u)
            return 0;
        if ((st & (QMP_START_SERDES | QMP_START_PCS)) !=
                (QMP_START_SERDES | QMP_START_PCS) || (ps & QMP_PCS_PHYSTATUS))
            return 0;
        uint32_t pipe = get32(i ? QMP_GCC_PIPE1 : QMP_GCC_PIPE0);
        if (pipe == ~0u || (pipe & MP_CLK_OFF) || !(pipe & MP_CLK_ENABLE))
            return 0;
    }
    for (unsigned i = 0; i < 2; ++i)
        q->pcs_after[i] = q->pcs_before[i];
    return 1;
}

static int qmp_clear_pipe_susphy(ewokos_addr_t base) {
    for (unsigned i = 0; i < 2; ++i) {
        ewokos_addr_t reg = base + DWC3_GUSB3PIPECTL + 4u * i;
        uint32_t v = get32(reg);
        if (v != ~0u && (v & GUSB3PIPECTL_SUSPHY))
            put32(reg, v & ~GUSB3PIPECTL_SUSPHY);
    }
    return 0;
}

static const char *qmp_phy_on(dwc3_qmp_t *q, unsigned i) {
    ewokos_addr_t b = q->base[i];
    uint32_t sr = get32(b + QMP_PCS_SW_RESET);
    uint32_t st = get32(b + QMP_PCS_START);
    uint32_t ps = get32(b + QMP_PCS_STATUS1);

    q->pcs_before[i] = sr;
    q->status[i] = ps;
    if (sr == ~0u || st == ~0u || ps == ~0u)
        return "phy-unreadable";
    if ((st & (QMP_START_SERDES | QMP_START_PCS)) ==
            (QMP_START_SERDES | QMP_START_PCS) && !(ps & QMP_PCS_PHYSTATUS)) {
        q->pcs_after[i] = sr;
        return NULL;
    }

    uint32_t pd = get32(b + QMP_PCS_POWER_DOWN);
    if (pd == ~0u)
        return "phy-unreadable";
    put32(b + QMP_PCS_POWER_DOWN, pd | QMP_PCS_SW_PWRDN);

    qmp_write_table(b, qmp_sc8280xp_serdes, QMP_SC8280XP_SERDES_NUM);

    /* The pipe clock is the PHY output fed back through GCC. Select the
     * PHY pipe parent before enabling the branch, as Linux does through
     * the clock framework. The pipe branch has no halt bit. */
    ewokos_addr_t mux = i ? QMP_GCC_PIPE1_SRC : QMP_GCC_PIPE0_SRC;
    uint32_t mv = get32(mux);
    if (mv == ~0u)
        return "pipe-mux";
    if ((mv & 3u) != 0)
        put32(mux, mv & ~3u);
    if (qmp_clk_on(i ? QMP_GCC_PIPE1 : QMP_GCC_PIPE0, 0) != 0) {
        q->clk_fail |= 1u << (2 + i);
        return "pipe-clk";
    }

    qmp_write_table(b, qmp_sc8280xp_tx, QMP_SC8280XP_TX_NUM);
    qmp_write_table(b, qmp_sc8280xp_rx, QMP_SC8280XP_RX_NUM);
    qmp_write_table(b, qmp_sc8280xp_pcs, QMP_SC8280XP_PCS_NUM);
    qmp_write_table(b, qmp_sc8280xp_pcs_usb, QMP_SC8280XP_PCS_USB_NUM);

    uint32_t cur = get32(b + QMP_PCS_SW_RESET);
    put32(b + QMP_PCS_SW_RESET, cur & ~QMP_PCS_SW_RESET_BIT);
    cur = get32(b + QMP_PCS_START);
    put32(b + QMP_PCS_START, cur | QMP_START_SERDES | QMP_START_PCS);

    uint64_t deadline = kernel_tic_ms(0) + 10;
    for (;;) {
        uint32_t s = get32(b + QMP_PCS_STATUS1);
        q->status[i] = s;
        if (s != ~0u && !(s & QMP_PCS_PHYSTATUS))
            break;
        if (kernel_tic_ms(0) > deadline) {
            q->pcs_after[i] = get32(b + QMP_PCS_SW_RESET);
            return "phy-timeout";
        }
        usleep(200);
    }
    q->pcs_after[i] = get32(b + QMP_PCS_SW_RESET);
    return NULL;
}

void dwc3_qmp_init(dwc3_qmp_t *q, ewokos_addr_t base) {
    memset(q, 0, sizeof(*q));
    q->stage = "board-skip";
    q->source = mp_board_source();
    if (!q->source)
        return;
    q->stage = "marker-skip";
    if (!qmp_marker_ok())
        return;
    q->stage = "map-failed";
    if (qmp_map_regions(q) != 0)
        return;
    q->stage = "gcc-map-failed";
    if (qmp_map_gcc() != 0)
        return;
    q->stage = "gdsc-off";
    uint32_t gdsc = get32(QMP_GCC_GDSC);
    if (gdsc == ~0u || !(gdsc & MP_PWR_ON))
        return;
    q->stage = "mp-gated";
    if (!mp_running(get32(MP_BLOCK + 0x10)) ||
            !mp_running(get32(MP_BLOCK + 0x1c)))
        return;
    q->stage = "reset-failed";
    if (qmp_already_up(q)) {
        q->stage = "ready";
        q->ok = 1;
        qmp_clear_pipe_susphy(base);
        return;
    }
    qmp_clear_pipe_susphy(base);
    if (qmp_reset_phys(q) != 0)
        return;
    q->stage = "clock-failed";
    if (qmp_clk_on(QMP_GCC_CLKREF0, 1) != 0) {
        q->clk_fail |= 1u << 0;
        return;
    }
    if (qmp_clk_on(QMP_GCC_CLKREF1, 1) != 0) {
        q->clk_fail |= 1u << 1;
        return;
    }
    if (qmp_clk_on(QMP_GCC_AUX, 1) != 0) {
        if (qmp_aux_rcg_enable() != 0 || qmp_clk_on(QMP_GCC_AUX, 1) != 0) {
            q->clk_fail |= 1u << 2;
            return;
        }
    }
    if (qmp_clk_on(QMP_GCC_COM_AUX, 1) != 0) {
        q->clk_fail |= 1u << 3;
        return;
    }
    q->stage = "phy-failed";
    for (unsigned i = 0; i < 2; ++i) {
        const char *err = qmp_phy_on(q, i);
        if (err) {
            q->stage = err;
            q->phy_fail |= 1u << i;
            return;
        }
    }
    q->stage = "ready";
    q->ok = 1;
    qmp_clear_pipe_susphy(base);
}

/* HCRST can restore the suspend policy; re-clear it and publish the
 * resulting GUSB3PIPECTL values for the acceptance log. */
void dwc3_qmp_post_reset(dwc3_qmp_t *q, ewokos_addr_t base) {
    if (!q->ok)
        return;
    for (unsigned i = 0; i < 2; ++i) {
        ewokos_addr_t reg = base + DWC3_GUSB3PIPECTL + 4u * i;
        uint32_t v = get32(reg);
        q->gusb3pipe[i] = v;
        if (v != ~0u && (v & GUSB3PIPECTL_SUSPHY))
            put32(reg, v & ~GUSB3PIPECTL_SUSPHY);
    }
}

int dwc3_qmp_report(const dwc3_qmp_t *q, char *buf, int size) {
    if (!buf || size <= 0)
        return 0;
    int n = snprintf(buf, size,
            "qmp=%s ok=%u src=%s mapped=%u clk_fail=%x rst_fail=%x phy_fail=%x\n"
            "qmp-pcs=%08x->%08x/%08x->%08x status=%08x/%08x pipe=%08x/%08x\n",
            q->stage ? q->stage : "none", q->ok,
            q->source ? q->source : "none", q->mapped,
            q->clk_fail, q->rst_fail, q->phy_fail,
            q->pcs_before[0], q->pcs_after[0],
            q->pcs_before[1], q->pcs_after[1],
            q->status[0], q->status[1],
            q->gusb3pipe[0], q->gusb3pipe[1]);
    return n < 0 ? 0 : n >= size ? size - 1 : n;
}
#endif
#endif
