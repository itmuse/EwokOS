/* Host-side test for the opt-in SC8280XP QMP USB3 UNI PHY bring-up.
 * The real dwc3.c runs against a register/DMA mock; no USB hardware or
 * firmware is required. It checks the Linux qmp_usb_power_on order and
 * the failure gates added for the Gaokun3 internal MP host. */
#include <assert.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <ewoksys/mmio.h>
#include <ewoksys/sys.h>
#include <ewoksys/syscall.h>
#include <ewoksys/kernel_tic.h>
#include <ewoksys/klog.h>
#include <bsp/dwc3.h>

#define BAR_VA 0x50000000ULL

static uint32_t bar_regs[0x10000 / 4];
static uint32_t gcc_regs[3 * 0x10000 / 4];
static uint32_t qmp_gcc_regs[0x10000 / 4];
static uint32_t qmp_regs[0x40000 / 4];

static uint64_t elapsed_us;
static uint64_t page_size;
static const char *board_machine;
static const char *usb_marker;
static const char *qmp_marker;
static int clock_halt_sticky;
static int reset_sticky;
static int phy_timeout;
static int fail_qmp_map;
static unsigned qmp_maps, gcc_maps, qmp_gcc_maps, reset_writes;

static uint32_t fake_get32(ewokos_addr_t addr);
static void fake_put32(ewokos_addr_t addr, uint32_t value);
static int fake_usleep(useconds_t us);
static FILE *fake_fopen(const char *path, const char *mode);

#undef get32
#undef put32
#define get32(addr) fake_get32(addr)
#define put32(addr, value) fake_put32(addr, value)
#define usleep fake_usleep
#define fopen fake_fopen
#include "../src/dwc3.c"
#undef fopen
#undef usleep

static uint32_t *reg_ptr(ewokos_addr_t addr) {
    if (addr >= QMP_VA_BASE && addr < QMP_VA_BASE + 0x40000)
        return &qmp_regs[(addr - QMP_VA_BASE) / 4];
    if (addr >= QMP_GCC_VA && addr < QMP_GCC_VA + 0x10000)
        return &qmp_gcc_regs[(addr - QMP_GCC_VA) / 4];
    if (addr >= MP_GCC_VA && addr < MP_GCC_VA + 3 * 0x10000)
        return &gcc_regs[(addr - MP_GCC_VA) / 4];
    if (addr >= BAR_VA && addr < BAR_VA + 0x10000)
        return &bar_regs[(addr - BAR_VA) / 4];
    assert(0);
    return NULL;
}

static uint32_t fake_get32(ewokos_addr_t addr) {
    return *reg_ptr(addr);
}

static void fake_put32(ewokos_addr_t addr, uint32_t value) {
    uint32_t *reg = reg_ptr(addr);
    int qmp_bcr = addr >= QMP_GCC_VA && addr <= QMP_GCC_VA + 0x24;

    if (qmp_bcr)
        ++reset_writes;
    if (addr == QMP_GCC_CLKREF0 || addr == QMP_GCC_CLKREF1 ||
            addr == QMP_GCC_AUX || addr == QMP_GCC_COM_AUX) {
        if (clock_halt_sticky)
            value |= MP_CLK_OFF;
        else
            value &= ~MP_CLK_OFF;
    }
    if (addr == QMP_GCC_PIPE0 || addr == QMP_GCC_PIPE1)
        value &= ~MP_CLK_OFF;
    if (!qmp_bcr || !reset_sticky)
        *reg = value;

    /* Complete the PHY start by clearing PCS_STATUS1.PHYSTATUS on the
     * START_CONTROL write. A timeout test leaves it set. */
    if (!phy_timeout && addr >= QMP_VA_BASE && addr < QMP_VA_BASE + 0x40000 &&
            ((addr - QMP_VA_BASE) & 0xfff) == 0x244 && (value & 3u) == 3u) {
        uint32_t *status = reg_ptr(addr - 0x244 + 0x214);
        *status = 0;
    }
}

static int fake_usleep(useconds_t us) {
    elapsed_us += us;
    return 0;
}

static FILE *fake_fopen(const char *path, const char *mode) {
    const char *text = NULL;
    assert(!strcmp(mode, "r"));
    if (!strcmp(path, "/etc/gaokun3-usb"))
        text = usb_marker;
    else if (!strcmp(path, "/etc/gaokun3-qmp"))
        text = qmp_marker;
    if (!text)
        return NULL;
    FILE *f = tmpfile();
    assert(f != NULL);
    assert(fputs(text, f) >= 0);
    rewind(f);
    return f;
}

int32_t kernel_tic_nsec(uint64_t *ns) {
    *ns = elapsed_us * 1000;
    return 0;
}

uint64_t kernel_tic_ms(int zone) {
    (void)zone;
    return elapsed_us / 1000;
}

void slog(const char *fmt, ...) {
    (void)fmt;
}

int sys_get_sys_info(sys_info_t *info) {
    memset(info, 0, sizeof(*info));
    info->page_size = (unsigned)page_size;
    strcpy(info->machine, board_machine);
    return 0;
}

ewokos_addr_t syscall3_raw(int code, ewokos_addr_t va, ewokos_addr_t pa,
        ewokos_addr_t size) {
    assert(code == SYS_MEM_MAP && size == page_size);
    if (va >= QMP_VA_BASE) {
        ++qmp_maps;
        return fail_qmp_map ? 0 : va;
    }
    if (va == QMP_GCC_VA) {
        assert(pa == (QMP_GCC_PA & ~(page_size - 1)));
        ++qmp_gcc_maps;
        return va;
    }
    if (va >= MP_GCC_VA && va < MP_GCC_VA + 3 * MP_GCC_WINDOW) {
        assert((pa & (page_size - 1)) == 0);
        ++gcc_maps;
        return va;
    }
    assert(0);
    return 0;
}

static void reset_env(uint64_t page) {
    memset(bar_regs, 0, sizeof bar_regs);
    memset(gcc_regs, 0, sizeof gcc_regs);
    memset(qmp_gcc_regs, 0, sizeof qmp_gcc_regs);
    memset(qmp_regs, 0, sizeof qmp_regs);
    elapsed_us = 0;
    page_size = page;
    board_machine = "radxa-dragon-qcom8gen3";
    usb_marker = "gaokun3-usb-mp-v1\n";
    qmp_marker = "gaokun3-qmp-v1\n";
    clock_halt_sticky = 0;
    reset_sticky = 0;
    phy_timeout = 0;
    fail_qmp_map = 0;
    qmp_maps = gcc_maps = qmp_gcc_maps = reset_writes = 0;
    _qmp_page_count = 0;
    _qmp_gcc_mapped = 0;
    mp_gcc_mapped = 0;

    /* Firmware's working MP power/clock baseline. */
    put32(MP_BLOCK + 4, 0xf822f000u);
    put32(MP_BLOCK + 0x10, 0x221u);
    put32(MP_BLOCK + 0x1c, 1u);
    put32(BAR_VA + DWC3_GUSB3PIPECTL, GUSB3PIPECTL_SUSPHY);
    put32(BAR_VA + DWC3_GUSB3PIPECTL + 4, GUSB3PIPECTL_SUSPHY);
}

static void seed_phy(dwc3_qmp_t *q) {
    assert(qmp_map_regions(q) == 0);
    assert(qmp_map_gcc() == 0);
    for (unsigned i = 0; i < 2; ++i) {
        put32(q->base[i] + QMP_PCS_SW_RESET, 1u);        /* held in reset */
        put32(q->base[i] + QMP_PCS_POWER_DOWN, 0u);
        put32(q->base[i] + QMP_PCS_START, 0u);
        put32(q->base[i] + QMP_PCS_STATUS1, QMP_PCS_PHYSTATUS);
    }
}

static void expect_success(unsigned page) {
    reset_env(page);
    dwc3_qmp_t q;
    seed_phy(&q);
    dwc3_qmp_init(&q, BAR_VA);

    assert(!strcmp(q.stage, "ready"));
    assert(q.ok == 1 && !q.clk_fail && !q.rst_fail && !q.phy_fail);
    assert(q.mapped >= 2);
    for (unsigned i = 0; i < 2; ++i) {
        assert(q.pcs_before[i] == 1u);
        assert(q.pcs_after[i] == 0u);
        assert(q.status[i] == 0u);
        assert((get32(QMP_GCC_BCR(i)) & 1u) == 0);
        assert((get32(QMP_GCC_BCR(2 + i)) & 1u) == 0);
        assert((get32(q.base[i] + 0x094) & 0xffu) == 0x1a); /* serdes */
        assert((get32(q.base[i] + 0x0e84) & 0xffu) == 0xa5); /* tx */
        assert((get32(q.base[i] + 0x02c4) & 0xffu) == 0xd0); /* pcs */
        assert((get32(q.base[i] + 0x123c) & 0xffu) == 0x07); /* pcs_usb */
    }
    assert(get32(QMP_GCC_CLKREF0) & MP_CLK_ENABLE);
    assert(get32(QMP_GCC_CLKREF1) & MP_CLK_ENABLE);
    assert(get32(QMP_GCC_AUX) & MP_CLK_ENABLE);
    assert(get32(QMP_GCC_COM_AUX) & MP_CLK_ENABLE);
    assert(get32(QMP_GCC_PIPE0) & MP_CLK_ENABLE);
    assert(get32(QMP_GCC_PIPE1) & MP_CLK_ENABLE);
    assert(!(get32(BAR_VA + DWC3_GUSB3PIPECTL) & GUSB3PIPECTL_SUSPHY));
    assert(!(get32(BAR_VA + DWC3_GUSB3PIPECTL + 4) & GUSB3PIPECTL_SUSPHY));

    /* HCRST may restore SUSPHY; post-reset clears it again. */
    put32(BAR_VA + DWC3_GUSB3PIPECTL, GUSB3PIPECTL_SUSPHY);
    put32(BAR_VA + DWC3_GUSB3PIPECTL + 4, GUSB3PIPECTL_SUSPHY);
    dwc3_qmp_post_reset(&q, BAR_VA);
    assert(q.gusb3pipe[0] & GUSB3PIPECTL_SUSPHY);
    assert(q.gusb3pipe[1] & GUSB3PIPECTL_SUSPHY);
    assert(!(get32(BAR_VA + DWC3_GUSB3PIPECTL) & GUSB3PIPECTL_SUSPHY));
    assert(!(get32(BAR_VA + DWC3_GUSB3PIPECTL + 4) & GUSB3PIPECTL_SUSPHY));
}

int main(void) {
    expect_success(4096);
    expect_success(16384);
    expect_success(65536);

    dwc3_qmp_t q;

    /* Firmware already started both PHYs: do not toggle the GCC resets. */
    reset_env(4096);
    seed_phy(&q);
    for (unsigned i = 0; i < 2; ++i) {
        put32(q.base[i] + QMP_PCS_SW_RESET, 0u);
        put32(q.base[i] + QMP_PCS_START, 3u);
        put32(q.base[i] + QMP_PCS_STATUS1, 0u);
    }
    put32(QMP_GCC_PIPE0, MP_CLK_ENABLE);
    put32(QMP_GCC_PIPE1, MP_CLK_ENABLE);
    reset_writes = 0;
    dwc3_qmp_init(&q, BAR_VA);
    assert(!strcmp(q.stage, "ready") && q.ok);
    assert(reset_writes == 0);

    reset_env(4096);
    qmp_marker = NULL;
    dwc3_qmp_init(&q, BAR_VA);
    assert(!strcmp(q.stage, "marker-skip") && !q.ok);

    reset_env(4096);
    board_machine = "TW220";
    dwc3_qmp_init(&q, BAR_VA);
    assert(!strcmp(q.stage, "board-skip") && !q.ok);

    reset_env(4096);
    put32(MP_BLOCK + 4, 0);
    seed_phy(&q);
    dwc3_qmp_init(&q, BAR_VA);
    assert(!strcmp(q.stage, "gdsc-off") && !q.ok);

    reset_env(4096);
    put32(MP_BLOCK + 0x10, MP_CLK_OFF | 0x221u);
    seed_phy(&q);
    dwc3_qmp_init(&q, BAR_VA);
    assert(!strcmp(q.stage, "mp-gated") && !q.ok);

    reset_env(4096);
    clock_halt_sticky = 1;
    seed_phy(&q);
    dwc3_qmp_init(&q, BAR_VA);
    assert(!strcmp(q.stage, "clock-failed") && !q.ok);
    assert(q.clk_fail & 1u);

    reset_env(4096);
    reset_sticky = 1;
    seed_phy(&q);
    dwc3_qmp_init(&q, BAR_VA);
    assert(!strcmp(q.stage, "reset-failed") && !q.ok);

    reset_env(4096);
    phy_timeout = 1;
    seed_phy(&q);
    dwc3_qmp_init(&q, BAR_VA);
    assert(!strcmp(q.stage, "phy-timeout") && !q.ok);

    printf("SC8280XP QMP USB3 UNI PHY bring-up passed\n");
    return 0;
}
