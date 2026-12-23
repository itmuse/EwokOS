/* Exercise the real QCOM8GEN3 host handoff, xHCI allocator and BSP routing with
 * register/DMA peers. No USB hardware or firmware is required. */
#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <ewoksys/mmio.h>
#include <bsp/xhci.h>

static uint32_t regs[3][0x10000 / 4];
static uint64_t elapsed_ms;
static unsigned fake_slot;
static unsigned fs3_short, fs3_bad_type;
static unsigned fs3_stuck, fs3_after, fs3_error, fs3_long;
static unsigned fs3_sim, fs3_resets, fs3_bsr, fs3_address, fs3_mps, fs3_cc;
#ifdef GK_RVN_MP7
static unsigned no_event, stop_code;
#endif
int32_t kernel_tic_nsec(uint64_t* ns) {
#ifdef GK_RVN_MP7
    if (no_event) ++elapsed_ms;
#endif
    *ns = elapsed_ms * 1000000;
    return 0;
}
static int stuck_device, stuck_reset, fail_mapping;
static unsigned reg_writes, role_resets;
static int gaokun, ignore_phy_write;
static unsigned gcc_page, gcc_maps, gcc_writes, gcc_reads, gcc_fail_map;
static uint32_t gcc_regs[3 * 65536 / 4];
static int sticky_ref;
static uint32_t hs2_phy[0x400 / 4];
static unsigned hs2_maps, hs2_reads, hs2_writes, fail_hs2_map, sticky_hs2;
static uint32_t database[0x20000 / 4];
static unsigned bcr_writes, bcr_fail, fail_step;
static int block_halt, block_run, connect_at_halt;
static unsigned mp_resets, arrival, bad_cfg;
#ifdef GK_RVN_MP7
#if GK_RVN_PHYC8
enum { PHY_STEPS = 25 };
static unsigned x0_writes, drop_x0_restore;
#else
enum { PHY_STEPS = 24 };
#endif
static unsigned guctl_writes, guctl_fault;
static const uint8_t phy_expected[][2] = {
    {0x94,2},{0x50,2},{0x54,0x8c},{0x58,0x3b},{0xa0,2},{0x58,0x3b},{0x60,1},
    {0x6c,0x63},{0x70,0xc8},{0x74,0x17},{0x78,3},
#if GK_RVN_PHYC8
    {0x6c,0x67},
#endif
    {0x5c,0xc1},{0x50,2},
    {0x84,0xe5},{0x84,0xa5},{0x54,0x8c},{0x80,0},{0x64,14},{0x64,14},
    {0x3c,1},{0x54,0x88},{0x50,0},{0x64,6},{0x94,0}
};
#else
enum { PHY_STEPS = 14 };
static const uint8_t phy_expected[][2] = {
    {0x94,2},{0x50,2},{0x54,0x8c},{0x58,0x3b},{0xa0,2},{0x58,0x3b},{0x60,1},
    {0x5c,0xc1},{0x64,14},{0x3c,1},{0x54,0x88},{0x50,0},{0x64,6},{0x94,0}
};
#endif
_Static_assert(sizeof phy_expected / sizeof phy_expected[0] == PHY_STEPS, "sequence size");
static const char *marker, *reset_marker;
static FILE *fake_open_marker(const char *path, const char *mode) {
    int reset = !strcmp(path, "/etc/gaokun3-hs2-reset");
    assert((reset || !strcmp(path,"/etc/gaokun3-usb")) && !strcmp(mode,"r"));
    const char *key = reset ? reset_marker : marker;
    if (!key) return NULL;
    FILE *f = tmpfile();
    assert(f && fputs(key, f) >= 0);
    rewind(f);
    return f;
}
static unsigned char dma_memory[1024 * 1024 + 0x10000];
static uint32_t fake_get32(ewokos_addr_t addr);
static void fake_put32(ewokos_addr_t addr, uint32_t value);
static int fake_usleep(useconds_t us);

#undef get32
#undef put32
#define get32(addr) fake_get32(addr)
#define put32(addr, value) fake_put32(addr, value)
#define usleep fake_usleep
#define fopen fake_open_marker
#include "../src/dwc3.c"
#undef fopen
#include "../src/xhci.c"
#include "../src/bsp_usb.c"
#undef usleep

static int reg_index(ewokos_addr_t addr, uint32_t* offset) {
    assert(addr >= XHCI_BAR_VA_BASE);
    uint32_t rel = (uint32_t)(addr - XHCI_BAR_VA_BASE);
    int id = rel / XHCI_BAR_MAP_SIZE;
    assert(id < 3 && (rel & 3) == 0);
    assert(id != fail_mapping);
    *offset = rel % XHCI_BAR_MAP_SIZE;
    return id;
}

static uint32_t *gcc_reg(ewokos_addr_t addr) {
    unsigned index = (unsigned)(addr - MP_GCC_VA) / 4;
    assert(index < sizeof(gcc_regs) / sizeof(*gcc_regs));
    return &gcc_regs[index];
}
static uint32_t fake_get32(ewokos_addr_t addr) {
    if (addr >= HS2_DB_VA) {
        assert(addr < HS2_DB_VA + sizeof database);
        return database[(addr - HS2_DB_VA) / 4];
    }
    if (addr >= HS2_VA) {
        assert(!*gcc_reg(MP_BCR(2)));
        assert(hs2_mapped && hs2_maps && addr < HS2_VA + 0x400);
        ++hs2_reads;
        return hs2_phy[(addr - HS2_VA) / 4];
    }
    if (addr >= MP_GCC_VA) {
        assert(mp_gcc_mapped == 7);
        ++gcc_reads;
        return *gcc_reg(addr);
    }
    uint32_t off;
    int id = reg_index(addr, &off);
    return regs[id][off / 4];
}

static void fake_put32(ewokos_addr_t addr, uint32_t value) {
    if (addr >= HS2_VA) {
        assert(hs2_mapped && hs2_maps && addr < HS2_VA + 0x400);
        unsigned off = addr - HS2_VA;
        if (bcr_writes) {
            assert(!regs[0][0x20/4] && regs[0][0x24/4] == USBSTS_HCH);
            assert(bcr_writes == 2 && !*gcc_reg(MP_BCR(2)));
            assert(off < 0x400 && hs2_writes < PHY_STEPS + 13);
            unsigned index = hs2_writes++;
            if (arrival && hs2_writes == PHY_STEPS)
                regs[0][(0x20 + XHCI_PORTSC(arrival))/4] = 0x603 | PORTSC_CSC;
            if (index < fail_step || !fail_step) {
                assert(index < PHY_STEPS && hs2_offset(hs2_sequence[index].reg) == off);
                assert(off == phy_expected[index][0] && (value & 255) == phy_expected[index][1]);
            }
#if GK_RVN_PHYC8
            if (off == 0x6c && ++x0_writes == 3 && drop_x0_restore) return;
#endif
            if (hs2_writes != fail_step)
                hs2_phy[off/4] = hs2_mirror(value & 255);
            return;
        }
        uint32_t diff = hs2_phy[off / 4] ^ value;
        assert((off == 0x3c && diff == 1) || (off == 0x64 && diff == 0xc) ||
                (off == 0x94 && diff == 2));
        ++hs2_writes;
        if (!sticky_hs2)
            hs2_phy[off / 4] = value;
        return;
    }
    if (addr >= MP_GCC_VA) {
        assert(mp_gcc_mapped == 7);
        if (addr == MP_BCR(2)) {
            assert(!regs[0][0x20/4] && regs[0][0x24/4] == USBSTS_HCH);
            assert(reset_marker && bcr_writes < 2 && value == 1 - bcr_writes);
            if (++bcr_writes != bcr_fail) *gcc_reg(addr) = value;
            return;
        }
        assert(addr >= MP_REF(0) && addr <= MP_REF(3));
        assert((*gcc_reg(addr) | 1u) == value);
        ++gcc_writes;
        if (!sticky_ref)
            *gcc_reg(addr) = value & ~MP_CLK_OFF;
        return;
    }
    uint32_t off;
    int id = reg_index(addr, &off);
    uint32_t* r = regs[id];
    ++reg_writes;
#ifdef GK_RVN_MP7
    if (off == DWC3_GUCTL) {
        assert(!id && mp_resets == 1 && !r[0x20/4] && r[0x24/4] == USBSTS_HCH);
        assert((r[off/4] ^ value) == MP_GUCTL_BIT);
        if (++guctl_writes == 1 && guctl_fault) {
            r[off/4] = value ^ 1u;
            return;
        }
    }
#endif
    if (ignore_phy_write && id == 0 && off == DWC3_GUSB2PHYCFG + 4)
        return;
    r[off / 4] = value;
    if (off == DWC3_GCTL && (value & GCTL_CORESOFTRESET))
        ++role_resets;
    if (off == DWC3_DCTL && !(value & DCTL_RUN_STOP) && id != stuck_device)
        r[DWC3_DSTS / 4] |= DSTS_DEVCTRLHLT;
    if (off == 0x20 + XHCI_USBCMD) {
        if (!id && !value && connect_at_halt)
            r[(0x20 + XHCI_PORTSC(3))/4] = 0x603 | PORTSC_CSC;
        if (!id && ((!value && block_halt) || (value == USBCMD_RUN && block_run)))
            return;
        if ((value & USBCMD_HCRST) && bcr_writes) {
            assert(!id && hs2_writes == PHY_STEPS);
            assert(r[0x24/4] == USBSTS_HCH && ++mp_resets == 1);
            r[(0x20 + XHCI_CONFIG)/4] = 0;
            r[(0x20 + XHCI_DCBAAP)/4] = 0;
            r[(0x20 + XHCI_CRCR)/4] = 0;
            r[(0x2000 + XHCI_IR0_ERSTBA)/4] = 0;
            r[(0x2000 + XHCI_IR0_ERDP)/4] = 0;
            r[(0x2000 + XHCI_IR0_ERSTSZ)/4] = 0;
            r[(0x20 + XHCI_PORTSC(1))/4] &= ~PORTSC_PP;
            r[DWC3_GUSB2PHYCFG/4 + 2] = bad_cfg ? 0 : 0x102540;
        }
        if ((value & USBCMD_HCRST) && id != stuck_reset)
            r[off / 4] = 0; /* HCRST self clears */
        r[(0x20 + XHCI_USBSTS) / 4] = (value & USBCMD_RUN) ? 0 : USBSTS_HCH;
    }
    if (fs3_sim && id == 0 && off == 0x20 + XHCI_PORTSC(3)) {
        r[off / 4] = 0x603;
        if (value & PORTSC_PR) {
            ++fs3_resets;
            r[off / 4] |= PORTSC_PRC | (fs3_stuck ? PORTSC_PR : 0);
        }
    }
    if (fs3_sim && !id && off == 0x1004) {
        xhci_hc_t *hc = &_xhcs[0];
        xhci_dev_t *dev = hc->slot_dev[1];
        xhci_ep_t *ep0 = &dev->eps[1];
        unsigned len = ep0->mps;
        assert(dev->root_port == 3 && (len == 8 || len == 64));
        assert(ep0->ring[0] == 0x01000680 && ep0->ring[1] == (len << 16));
        assert(ep0->ring[2] == 8 && ep0->ring[3] == (TRB_TYPE(TRB_SETUP) | TRB_IDT | TRB_TRT_IN | 1));
        assert(ep0->ring[6] == len && (ep0->ring[7] & TRB_DIR_IN));
        assert(ep0->ring[11] == (TRB_TYPE(TRB_STATUS) | TRB_IOC | 1));
        uint8_t *desc = ((xhci_arena_t *)dev->arena)->virt + ARENA_OFF_CTRL_BUF;
        /* Device descriptor captured on Gaokun3 USB2/MP2 with RVN-KB12. */
        const uint8_t rvn[] = {18,1,1,1,0,0,0,8,0xd1,0x12,0xb8,0x10,3,0,0,0,0,1};
        memcpy(desc, rvn, len == 8 ? 8 : sizeof rvn);
        if (fs3_bad_type) desc[1] = 2;
        desc[7] = fs3_mps;
        assert(hc->evt_deq + 1 < EVT_TRBS);
        uint32_t *e = &hc->evt[hc->evt_deq * 4];
#ifdef GK_RVN_MP7
        if (no_event) {
            if (no_event == 2) regs[0][(0x20 + XHCI_USBSTS)/4] = USBSTS_HCE;
            return;
        }
#endif
        if (fs3_error) {
            uint64_t trb = ep0->ring_phys + (fs3_error - 1) * 16;
            e[0] = (uint32_t)trb;
            e[1] = (uint32_t)(trb >> 32);
            e[2] = (CC_TX_ERR << 24) | 23;
            e[3] = TRB_TYPE(TRB_EVT_XFER) | (1u << 24) | (1u << 16) | hc->evt_cycle;
            return;
        }
        unsigned got = fs3_short ? 7 : len == 8 ? 8 : sizeof rvn;
        for (unsigned i = got == len; i < 2; ++i, e += 4) {
            uint64_t trb = ep0->td_last_phys - (i ? 0 : 16);
            e[0] = (uint32_t)trb;
            e[1] = (uint32_t)(trb >> 32);
            e[2] = i ? CC_SUCCESS << 24 : (CC_SHORT_PKT << 24) | (len - got);
            e[3] = TRB_TYPE(TRB_EVT_XFER) | (1u << 24) | (1u << 16) | hc->evt_cycle;
        }
    }
    if (off == 0x1000) { /* command doorbell */
        xhci_hc_t* hc = &_xhcs[id];
        uint32_t* e = &hc->evt[hc->evt_deq * 4];
        e[0] = (uint32_t)hc->cmd_trb_phys;
        e[1] = (uint32_t)(hc->cmd_trb_phys >> 32);
        e[2] = CC_SUCCESS << 24;
        if (fs3_sim) {
            unsigned offset = (hc->cmd_trb_phys - hc->cmd_phys) / 4;
            uint32_t d3 = hc->cmd[offset + 3];
#ifdef GK_RVN_MP7
            if (TRB_GET_TYPE(d3) == TRB_STOP_EP && stop_code) {
                assert(no_event && hc->evt_deq + 1 < EVT_TRBS);
                memcpy(e+4, e, sizeof(uint32_t)*3);
                uint64_t trb = hc->slot_dev[1]->eps[1].ring_phys;
                e[0] = (uint32_t)trb;
                e[1] = (uint32_t)(trb >> 32);
                e[2] = (stop_code << 24) | 8;
                e[3] = TRB_TYPE(TRB_EVT_XFER) | (1u << 24) | (1u << 16) | hc->evt_cycle;
                e += 4;
            }
#endif
            if (TRB_GET_TYPE(d3) == TRB_ADDR_DEV) {
                xhci_dev_t *dev = hc->slot_dev[1];
                uint32_t *ep = ictx(dev, 2);
                if (d3 & TRB_BSR) {
                    assert(id == 0 && dev->root_port == 3 && (ep[1] >> 16) == hc->fs3.last_request);
                    ++fs3_bsr;
                } else if (dev->eps[1].enq) {
                    assert(fs3_resets && (ep[1] >> 16) == fs3_mps);
                    assert(ep[2] == (uint32_t)dev->eps[1].ring_phys + 49);
                    ++fs3_address;
                } else {
                    e[2] = fs3_cc << 24;
                }
            }
        }
        e[3] = TRB_TYPE(TRB_EVT_CMD) | (fake_slot << 24) | hc->evt_cycle;
    }
}

static int fake_usleep(useconds_t us) {
    if (fs3_sim && us == 200000)
        ++fs3_long;
    if (fs3_after && us >= 50000)
        regs[0][(0x20 + XHCI_PORTSC(3))/4] = fs3_after;
    elapsed_ms += (us + 999) / 1000;
    return 0;
}
uint64_t kernel_tic_ms(int zone) { (void)zone; return elapsed_ms; }
void slog(const char* fmt, ...) { (void)fmt; }
ewokos_addr_t dma_alloc(uint32_t size) {
    assert(size == sizeof(dma_memory));
    return (ewokos_addr_t)dma_memory;
}
ewokos_addr_t dma_phy_addr(ewokos_addr_t addr) {
    assert(addr == (ewokos_addr_t)dma_memory);
    return 0xc8600000;
}
int sys_get_sys_info(sys_info_t* info) {
    memset(info, 0, sizeof(*info));
    info->page_size = gcc_page;
    qcom8gen3_platform_data_t pd = {.fb = {.width = 1600, .height = 2560}};
    memcpy(info->platform_data, &pd, sizeof pd);
    strcpy(info->machine, gaokun == 2 ? "radxa-dragon-qcom8gen3" : gaokun ? "MateBook Gaokun3" : "TW220");
    return 0;
}
ewokos_addr_t syscall3_raw(int code, ewokos_addr_t va, ewokos_addr_t pa,
        ewokos_addr_t size) {
    if (va == HS2_DB_VA) {
        assert(pa == 0x80860000 && size == sizeof database);
        return va;
    }
    if (va >= 0x50060000) {
        assert(va == (0x50069000u & ~(gcc_page - 1u)));
        assert(pa == (0x088e9000u & ~(gcc_page - 1u)));
        assert(code == SYS_MEM_MAP && size == gcc_page);
        ++hs2_maps;
        return fail_hs2_map ? 0 : va;
    }
    if (va >= MP_GCC_VA) {
        unsigned i = (va - MP_GCC_VA) / MP_GCC_WINDOW;
        const unsigned phys[] = {0x112008, 0x18c044, 0x1ab004};
        const ewokos_addr_t virt[] = {MP_BCR(0), MP_REF(0), MP_BLOCK + 4};
        assert(i < 3 && code == SYS_MEM_MAP && size == gcc_page);
        assert(pa == (phys[i] & ~(gcc_page - 1u)));
        assert(va == (virt[i] & ~(ewokos_addr_t)(gcc_page - 1u)));
        ++gcc_maps;
        return i == gcc_fail_map ? 0 : va;
    }
    assert(code == SYS_MEM_MAP && size == XHCI_BAR_MAP_SIZE);
    int id = (va - XHCI_BAR_VA_BASE) / XHCI_BAR_MAP_SIZE;
    assert(id >= 0 && id < 3 && pa == QCOM8GEN3_XHCI_PHY_BASE[id]);
    return id == fail_mapping ? 0 : va;
}

int32_t sys_interrupt_setup(uint32_t irq, interrupt_handler_t* handler) {
    assert(handler->data < BSP_USB_NUM_XHC);
    assert(irq == QCOM8GEN3_XHCI_IRQ[handler->data]);
    return -1; /* Exercise firmware without usable IRQs. */
}

static void setup(void) {
    fake_slot = 1;
#ifdef GK_RVN_MP7
    no_event = stop_code = 0;
#endif
    fs3_mps = 8;
    fs3_short = fs3_bad_type = 0;
    fs3_sim = fs3_resets = fs3_bsr = fs3_address = 0;
    fs3_stuck = fs3_after = fs3_error = fs3_long = 0;
    hs2_maps = hs2_reads = hs2_writes = hs2_mapped = fail_hs2_map = sticky_hs2 = 0;
    memset(hs2_phy, 0, sizeof(hs2_phy));
    memset(&_msc, 0, sizeof(_msc));
    memset(gcc_regs, 0, sizeof(gcc_regs));
    gcc_page = 16384;
    gcc_maps = gcc_reads = gcc_writes = mp_gcc_mapped = sticky_ref = 0;
    gcc_fail_map = 3;
    gaokun = ignore_phy_write = 0;
    marker = reset_marker = NULL;
    _hs2_reset = (dwc3_hs2_reset_t){0};
    bcr_writes = bcr_fail = fail_step = 0;
    block_halt = block_run = connect_at_halt = 0;
    mp_resets = arrival = bad_cfg = 0;
    memset(regs, 0, sizeof(regs));
    memset(_xhcs, 0, sizeof(_xhcs));
    memset(_xhc_mapped, 0, sizeof(_xhc_mapped));
    _inited = false;
    stuck_device = stuck_reset = fail_mapping = -1;
    elapsed_ms = reg_writes = role_resets = 0;
    for (int i = 0; i < 3; ++i) {
        uint32_t* r = regs[i];
        r[0] = 0x01100020;
        r[XHCI_HCSPARAMS1 / 4] = ((i == 0 ? 6u : 2u) << 24) | 16;
        r[XHCI_HCSPARAMS2 / 4] = 2u << 27; /* two scratchpads */
        r[XHCI_HCCPARAMS1 / 4] = 1u << 2; /* 64-byte contexts */
        r[XHCI_DBOFF / 4] = 0x1000;
        r[XHCI_RTSOFF / 4] = 0x2000;
        r[(0x20 + XHCI_USBSTS) / 4] = USBSTS_HCH;
        r[(0x20 + XHCI_PAGESIZE) / 4] = 1 | 4; /* 4K and 16K */
        r[DWC3_GSNPSID / 4] = 0x5533330a;
        r[DWC3_GCTL / 4] = GCTL_PRTCAP_HOST | 0x100;
        r[DWC3_GUSB2PHYCFG / 4] = GUSB2PHYCFG_SUSPHY | 0x200;
        r[DWC3_GUSB3PIPECTL / 4] = GUSB3PIPECTL_SUSPHY | 0x80;
    }
}

static void test_roles(void) {
    setup();
    ewokos_addr_t base = XHCI_BAR_VA_BASE + XHCI_BAR_MAP_SIZE;
    assert(dwc3_host_prepare(1, base) == 0);
    assert(role_resets == 0); /* preserve firmware host setup */
    assert(regs[1][DWC3_GCTL / 4] == (GCTL_PRTCAP_HOST | 0x100));
    assert(regs[1][DWC3_GUSB2PHYCFG / 4] == 0x200);
    assert(regs[1][DWC3_GUSB3PIPECTL / 4] == 0x80);
    regs[1][DWC3_GCTL / 4] = (2u << 12) | 0x100;
    regs[1][DWC3_DCTL / 4] = DCTL_RUN_STOP;
    assert(dwc3_host_prepare(1, base) == 0);
    assert(role_resets == 1 && elapsed_ms == 100);
    assert(!(regs[1][DWC3_DCTL / 4] & DCTL_RUN_STOP));
    assert(regs[1][DWC3_GCTL / 4] == (GCTL_PRTCAP_HOST | 0x100));

    setup();
    regs[1][DWC3_GCTL / 4] = 2u << 12;
    regs[1][DWC3_DCTL / 4] = DCTL_RUN_STOP;
    stuck_device = 1;
    assert(dwc3_host_prepare(1, base) == -1);
    assert(elapsed_ms > 500 && role_resets == 0);
    assert(regs[1][DWC3_GCTL / 4] == 2u << 12);
    setup();
    regs[1][DWC3_GSNPSID / 4] = 0xffffffff;
    assert(dwc3_host_prepare(1, base) == -1 && reg_writes == 0);
}

static void test_controllers(void) {
    setup();
    assert(bsp_usb_init() == 0);
    assert(bsp_usb_root_port_count() == 10);
    for (int p = 1; p <= 10; ++p) {
        int local;
        xhci_hc_t* hc = flat_to_xhc(p, &local);
        int id = p <= 6 ? 0 : (p <= 8 ? 1 : 2);
        assert(hc == &_xhcs[id]);
        assert(local == p - (id == 0 ? 0 : (id == 1 ? 6 : 8)));
        assert((hc->cmd_phys & 0xffff) + RING_BYTES <= 0x10000);
        uint64_t* scratch = (uint64_t*)(_pool.virt + hc->dcbaa[0] - _pool.bus);
        assert((scratch[0] & 0x3fff) == 0 && (scratch[1] & 0x3fff) == 0);
    }
    assert(flat_to_xhc(11, NULL) == NULL);

    /* A reset of USB-C0 must not damage USB-A or USB-C1, even with the same
     * local slot id on all controllers. Run real command/event processing. */
    xhci_dev_t devices[3];
    for (int i = 0; i < 3; ++i) {
        assert(xhci_device_attach(&_xhcs[i], 1, XHCI_SPEED_HIGH, NULL, 0,
                    &devices[i]) == 0);
        assert(devices[i].slot_id == 1);
        devices[i].eps[1].ring[0] = 0xaabb0000u + i;
        _xhcs[i].cmd[0] = 0xccdd0000u + i;
    }
    uint64_t cmd_addr = _xhcs[1].cmd_phys;
    assert(qcom8gen3_xhci_start(1) == 0);
    assert(_xhcs[1].cmd_phys == cmd_addr); /* recycle, without leaking */
    for (int i = 0; i < 3; i += 2) {
        assert(_xhcs[i].cmd[0] == 0xccdd0000u + i);
        assert(devices[i].eps[1].ring[0] == 0xaabb0000u + i);
        assert(_xhcs[i].slot_dev[1] == &devices[i]);
        assert(((xhci_arena_t*)devices[i].arena)->used);
        assert(xhci_configure_hub(&devices[i], 4) == 0);
    }
    assert(!((xhci_arena_t*)devices[1].arena)->used);
    assert(xhci_device_attach(&_xhcs[1], 1, XHCI_SPEED_HIGH, NULL, 0,
                &devices[1]) == 0);
    assert(devices[0].arena != devices[1].arena &&
            devices[1].arena != devices[2].arena);

    regs[2][(0x20 + XHCI_PORTSC(2)) / 4] = PORTSC_CCS | PORTSC_CSC;
    assert(bsp_usb_root_port_connected(10));
    assert(bsp_usb_root_port_changes() & (1u << 9));
    _xhcs[0].present = false;
    assert(bsp_usb_root_port_count() == 10);
    assert(flat_to_xhc(1, NULL) == NULL);
    int local;
    assert(flat_to_xhc(9, &local) == &_xhcs[2] && local == 1);
    regs[2][(0x20 + XHCI_PORTSC(2)) / 4] = PORTSC_CCS | PORTSC_CSC;
    assert(bsp_usb_root_port_changes() & (1u << 9));
}

static void test_missing_controller(void) {
    setup();
    fail_mapping = 1;
    assert(bsp_usb_init() == 0);
    assert(bsp_usb_root_port_count() == 8);
    int local;
    assert(flat_to_xhc(7, &local) == &_xhcs[2] && local == 1);
    assert(!_xhc_mapped[1] && _xhcs[0].present && _xhcs[2].present);
    setup();
    stuck_reset = 1;
    assert(bsp_usb_init() == 0);
    assert(!_xhcs[1].present && _xhcs[0].present && _xhcs[2].present);
    assert(bsp_usb_root_port_count() == 8);
}

/* A Type-C dock with a disk slot and a removable USB keyboard. Simulate
 * xHCI slot IDs and a completed interrupt IN, not just root-port status. */
static void test_dock_keyboard(void) {
    setup();
    assert(bsp_usb_init() == 0);
    bsp_usb_dev_t* hub = bsp_usb_device_attach(7, BSP_USB_SPEED_HIGH, NULL, 0);
    assert(hub && bsp_usb_device_configure_hub(hub, 4) == 0);
    fake_slot = 2;
    bsp_usb_dev_t* disk = bsp_usb_device_attach(7, BSP_USB_SPEED_HIGH, hub, 1);
    assert(disk && disk->xdev.route == 1);
    xhci_hc_t* hc = &_xhcs[1];
    fake_slot = 3;
    for (int pass = 0; pass < 2; ++pass) {
        bsp_usb_dev_t* kbd = bsp_usb_device_attach(7, BSP_USB_SPEED_LOW, hub, 2);
        assert(kbd && kbd->xdev.hc == hc && kbd->xdev.root_port == 1);
        assert(kbd->xdev.route == 2 && kbd->xdev.tt_slot == 1 && kbd->xdev.tt_port == 2);
        assert(bsp_usb_int_in_open(kbd, 0x81, 8, 10) == 0);
        uint8_t report[8] = {0};
        assert(bsp_usb_int_in_poll(kbd, 0x81, report, sizeof(report)) == 0);
        xhci_ep_t* ep = &kbd->xdev.eps[3];
        assert(ep->in_flight);
        ep->data[2] = (uint8_t)(4 + pass);
        uint32_t* event = &hc->evt[hc->evt_deq * 4];
        event[0] = (uint32_t)ep->td_last_phys;
        event[1] = (uint32_t)(ep->td_last_phys >> 32);
        event[2] = CC_SUCCESS << 24;
        event[3] = TRB_TYPE(TRB_EVT_XFER) | (3u << 24) | (3u << 16) | hc->evt_cycle;
        assert(bsp_usb_int_in_poll(kbd, 0x81, report, sizeof(report)) == 8);
        assert(report[2] == 4 + pass && ep->in_flight);
        bsp_usb_device_detach(kbd);
        assert(hc->slot_dev[3] == NULL && hc->slot_dev[2] == &disk->xdev);
        assert(_xhc_dev_count[1] == 2);
    }
    bsp_usb_device_detach(disk);
    bsp_usb_device_detach(hub);
    assert(_xhc_dev_count[1] == 0);
}

static void test_gaokun_mp(void) {
    setup();
    dwc3_mp_state_t state;
    uint32_t *phy = &regs[0][DWC3_GUSB2PHYCFG / 4];
    for (unsigned i = 0; i < 4; ++i)
        phy[i] = GUSB2PHYCFG_SUSPHY | 0x200u | i;
    dwc3_mp_prepare(XHCI_BAR_VA_BASE, 6, &state);
    assert(!reg_writes && !strcmp(state.stage, "board-skip"));
    marker = "gaokun3-usb-mp-v1\n";
    assert(!mp_board_source()); /* marked image on an unrelated explicit model */
    gaokun = 2;
    marker = NULL;
    assert(!mp_board_source());
    marker = "gaokun3-usb-mp-v1\n!";
    assert(!mp_board_source());
    marker = "gaokun3-usb-mp-v1\n";
    dwc3_mp_prepare(XHCI_BAR_VA_BASE, 2, &state);
    assert(!strcmp(state.source, "marker"));
    assert(!reg_writes && !strcmp(state.stage, "layout-skip"));
    regs[0][DWC3_GSNPSID / 4] = ~0u;
    dwc3_mp_prepare(XHCI_BAR_VA_BASE, 6, &state);
    assert(!reg_writes && !strcmp(state.stage, "id-skip"));
    regs[0][DWC3_GSNPSID / 4] = 0x33310000;
    regs[0][DWC3_GCTL / 4] = 2u << 12;
    dwc3_mp_prepare(XHCI_BAR_VA_BASE, 6, &state);
    assert(!reg_writes && !strcmp(state.stage, "role-skip"));
    regs[0][DWC3_GCTL / 4] = GCTL_PRTCAP_HOST;
    phy[0] = 0;
    phy[2] = ~0u;
    phy[3] |= 1u << 31;
    ignore_phy_write = 1;
    dwc3_mp_prepare(XHCI_BAR_VA_BASE, 6, &state);
    assert(reg_writes == 1 && state.skipped == 13 && state.after == 2);
    assert(!strcmp(state.stage, "write-failed"));

    setup();
    gaokun = 1;
    for (unsigned i = 0; i < 4; ++i)
        phy[i] = GUSB2PHYCFG_SUSPHY | 0x200u | i;
    assert(bsp_usb_init() == 0 && !role_resets);
    for (unsigned i = 0; i < 4; ++i)
        assert(phy[i] == (0x200u | i));
    assert(regs[0][DWC3_GUSB3PIPECTL / 4] == (GUSB3PIPECTL_SUSPHY | 0x80));
    uint32_t *port = &regs[0][(0x20 + XHCI_PORTSC(3)) / 4];
    *port = PORTSC_CCS | PORTSC_CSC | PORTSC_PP;
    regs[1][(0x20 + XHCI_PORTSC(1)) / 4] = PORTSC_CCS | PORTSC_PED | PORTSC_PP;
    unsigned writes = reg_writes;
    char buf[4096], small[10];
    int n = bsp_usb_port_status(buf, sizeof(buf));
    assert(n == (int)strlen(buf) && strstr(buf, "mp=ready usb2_susphy=f->0 skip=0"));
    assert(strstr(buf, "root=3 hc=0 port=3 PORTSC=00020201 ccs=1 pp=1 ped=0"));
    assert(strstr(buf, "root=7 hc=1 port=1 PORTSC=00000203 ccs=1 pp=1 ped=1"));
    assert(bsp_usb_port_status(NULL, 3) == 0 && bsp_usb_port_status(small, 0) == 0);
    assert(bsp_usb_port_status(small, sizeof(small)) == 9 && !small[9]);
    assert(reg_writes == writes && (*port & PORTSC_CSC));
    assert(bsp_usb_root_port_changes() & (1u << 2));

    setup();
    gaokun = 2;
    marker = "gaokun3-usb-mp-v1\n";
    fail_mapping = 1;
    assert(bsp_usb_init() == 0);
    assert(!strcmp(_mp.source, "marker") && _mp.before == 1 && _mp.after == 0);
    bsp_usb_port_status(buf, sizeof(buf));
    assert(strstr(buf, "hc1 usb0-type-c mapped=0 present=0"));
    assert(strstr(buf, "root=7 hc=2 port=1"));
}

static void setup_mp_clocks(void) {
    setup();
    gaokun = 2;
    marker = "gaokun3-usb-mp-v1\n";
    for (unsigned i = 0; i < 4; ++i) {
        regs[0][DWC3_GUSB2PHYCFG / 4 + i] = 0x240;
        *gcc_reg(MP_REF(i)) = MP_CLK_OFF | 0x20;
    }
    for (unsigned p = 1; p <= 6; ++p)
        regs[0][(0x20 + XHCI_PORTSC(p)) / 4] = 0x2a0;
    regs[1][(0x20 + XHCI_PORTSC(1)) / 4] = PORTSC_CCS | PORTSC_PED | PORTSC_PP;
    *gcc_reg(MP_BLOCK + 4) = MP_PWR_ON;
    *gcc_reg(MP_BLOCK + 0x10) = 1;
    *gcc_reg(MP_BLOCK + 0x1c) = 1;
}

static void test_mp_clocks(void) {
    for (unsigned page = 4096; page <= 65536; page *= 4) {
        setup_mp_clocks();
        gcc_page = page;
        assert(bsp_usb_init() == 0 && gcc_maps == 3 && gcc_writes == 4);
        assert(!strcmp(_mp.clock_stage, "enabled") && _mp.requested == 15);
        for (unsigned i = 0; i < 4; ++i)
            assert(*gcc_reg(MP_REF(i)) == 0x21);
        assert(bsp_usb_root_port_connected(7));
    }
    setup_mp_clocks();
    gaokun = 0;
    assert(bsp_usb_init() == 0 && !gcc_maps && !gcc_writes);
    setup_mp_clocks();
    gcc_fail_map = 1;
    assert(bsp_usb_init() == 0 && !gcc_reads && !gcc_writes);
    assert(!strcmp(_mp.clock_stage, "map-failed"));
    setup_mp_clocks();
    *gcc_reg(MP_BLOCK + 4) = 0;
    assert(bsp_usb_init() == 0 && !gcc_writes && !strcmp(_mp.clock_stage, "mp-gated"));
    setup_mp_clocks();
    *gcc_reg(MP_BLOCK + 0x1c) = MP_CLK_OFF;
    assert(bsp_usb_init() == 0 && !gcc_writes);
    setup_mp_clocks();
    regs[0][(0x20 + XHCI_PORTSC(5)) / 4] |= PORTSC_CCS;
    assert(bsp_usb_init() == 0 && !gcc_writes && !strcmp(_mp.clock_stage, "busy"));
    setup_mp_clocks();
    *gcc_reg(MP_BCR(1)) = 1;
    *gcc_reg(MP_REF(2)) = 1;
    *gcc_reg(MP_REF(3)) = ~0u;
    sticky_ref = 1;
    assert(bsp_usb_init() == 0 && gcc_writes == 1 && elapsed_ms < 100);
    assert(_mp.requested == 1 && _mp.reset == 2 && _mp.failed == 1 && _mp.invalid == 8);
    assert(!strcmp(_mp.clock_stage, "timeout"));
}

static void test_mp_history(void) {
    setup_mp_clocks();
    assert(bsp_usb_init() == 0);
    uint32_t *port = &regs[0][(0x20 + XHCI_PORTSC(3)) / 4];
    *port = PORTSC_CCS | PORTSC_CSC | PORTSC_PP;
    xhci_hc_t *hc = &_xhcs[0];
    hc->evt[0] = 3u << 24;
    hc->evt[3] = TRB_TYPE(TRB_EVT_PORT) | hc->evt_cycle;
    xhci_process_events(hc);
    *port = PORTSC_CSC | 0x2a0;
    assert(bsp_usb_root_port_changes() & 4);
    *port = 0x2a0;
    assert(!(bsp_usb_root_port_changes() & 4));
    char buf[4096];
    unsigned writes = reg_writes, reads = gcc_reads;
    int n = bsp_usb_port_status(buf, sizeof(buf));
    assert(n == (int)strlen(buf) && strstr(buf, "gcc=enabled"));
    assert(strstr(buf, "boot=000002a0 psc=1 acks=1 up=1 down=1 seen_ccs=1 seen=00020001 change=000202a0"));
    assert(strstr(buf, "root=7 hc=1 port=1"));
    assert(writes == reg_writes && reads == gcc_reads && gcc_writes == 4);
    /* A PSC without a sampled CCS edge must survive the empty-host fast
     * path on systems with no IRQ registration. */
    hc->evt[4] = 4u << 24;
    hc->evt[7] = TRB_TYPE(TRB_EVT_PORT) | hc->evt_cycle;
    assert(bsp_usb_root_port_changes() & 8);
    assert(hc->history[3].psc_events == 1 && !hc->history[3].rises);
}

static void setup_hs2(unsigned page) {
    setup_mp_clocks();
    gcc_page = page;
    for (unsigned i = 0; i < 4; ++i)
        *gcc_reg(MP_REF(i)) = 1;
    assert(!bsp_usb_init() && !hs2_maps && !hs2_reads && !hs2_writes);
    elapsed_ms = 100;
    hs2_phy[0x3c/4] = 0x20;
    hs2_phy[0x58/4] = 0x30;
    hs2_phy[0x5c/4] = 1;
    hs2_phy[0x60/4] = 1;
    hs2_phy[0x64/4] = 0x88;
    hs2_phy[0x94/4] = 0x22;
    hs2_phy[0xa0/4] = 2;
}

static void test_hs2(void) {
    char out[4096], tiny[4];
    /* Captured on Gaokun3 with no internal port reporting a connection. */
    setup_hs2(4096);
    hs2_phy[0x3c/4] = 0x01010101;
    hs2_phy[0x54/4] = 0x8c8c8c8c;
    hs2_phy[0x58/4] = 0x3b3b3b3b;
    hs2_phy[0x5c/4] = 0xc1c1c1c1;
    hs2_phy[0x60/4] = 0x01010101;
    hs2_phy[0x64/4] = 0x06060606;
    hs2_phy[0x94/4] = 0;
    hs2_phy[0xa0/4] = 0x02020202;
    assert(bsp_usb_hs2(out,sizeof(out),0) && strstr(out,"hs2=siddq"));
    assert(strstr(out,"format=mirrored siddq=1 forced_suspend=0"));
    assert(strstr(out,"cmn0=8c8c8c8c") && strstr(out,"armed=0"));
    assert(bsp_usb_hs2(out,sizeof(out),1) && !hs2_writes && hs2_reads == 20);
    /* Even an otherwise eligible mirrored sample must never arm recovery. */
    setup_hs2(4096);
    for (unsigned i = 0; i < sizeof(hs2_off); ++i)
        hs2_phy[hs2_off[i]/4] *= 0x01010101u;
    assert(bsp_usb_hs2(out,sizeof(out),0) && strstr(out,"mirrored-read-only"));
    assert(strstr(out,"format=mirrored siddq=0 forced_suspend=1"));
    assert(bsp_usb_hs2(out,sizeof(out),1) && !hs2_writes && hs2_reads == 20);
    const uint32_t bad[] = { 0x88, 0x88888889, 0xffffffff };
    for (unsigned i = 0; i < sizeof(bad)/sizeof(bad[0]); ++i) {
        hs2_phy[0x64/4] = bad[i];
        assert(bsp_usb_hs2(out,sizeof(out),0) && strstr(out,"invalid-register"));
        assert(!strstr(out,"forced_suspend=") && !hs2_writes);
    }
    for (unsigned page = 4096; page <= 65536; page *= 4) {
        setup_hs2(page);
        assert(bsp_usb_port_status(out,sizeof(out)) > 0 && !hs2_maps);
        assert(bsp_usb_hs2(out,sizeof(out),1) > 0 && strstr(out, "probe-required"));
        assert(!hs2_maps && !strstr(out, "before"));
        int n = bsp_usb_hs2(out,sizeof(out),0);
        assert(n == (int)strlen(out) && strstr(out, "outcome=armed"));
        assert(hs2_maps == 1 && hs2_reads == 20 && !hs2_writes);
        assert(bsp_usb_port_status(out,sizeof(out)) > 0 && strstr(out,"cached=1"));
        assert(hs2_reads == 20);
        assert(bsp_usb_hs2(out,sizeof(out),1) > 0 && strstr(out,"outcome=success"));
        assert(strstr(out,"ctrl2=88 cfg0=22") && strstr(out,"ctrl2=84 cfg0=20"));
        assert(hs2_writes == 3 && !gcc_writes && !role_resets);
        assert(hs2_phy[0x3c/4] == 0x21 && bsp_usb_root_port_connected(7));
        assert(bsp_usb_hs2(out,sizeof(out),1) > 0 && strstr(out,"cached=1"));
        assert(bsp_usb_hs2(tiny,sizeof(tiny),0) == 3 && tiny[3] == 0 && hs2_writes == 3);
    }
    setup_hs2(4096);
    *gcc_reg(MP_REF(2)) = MP_CLK_OFF;
    assert(bsp_usb_hs2(out,sizeof(out),0) && strstr(out,"clock-or-reset") && !hs2_maps);
    setup_hs2(4096);
    regs[0][(0x20 + XHCI_PORTSC(6)) / 4] |= PORTSC_CCS;
    assert(bsp_usb_hs2(out,sizeof(out),0) && strstr(out,"mp-busy") && !hs2_maps);
    setup_hs2(4096);
    _msc.claimed = true;
    assert(bsp_usb_hs2(out,sizeof(out),0) && strstr(out,"mp-busy") && !hs2_maps);
    setup_hs2(4096);
    fail_hs2_map = 1;
    assert(bsp_usb_hs2(out,sizeof(out),0) && strstr(out,"map-failed") && !hs2_reads);
    setup_hs2(4096);
    hs2_phy[0x50/4] = 2;
    assert(bsp_usb_hs2(out,sizeof(out),0) && strstr(out,"hs2=por"));
    assert(bsp_usb_hs2(out,sizeof(out),1) && !hs2_writes);
    setup_hs2(4096);
    hs2_phy[0x54/4] = 4;
    assert(bsp_usb_hs2(out,sizeof(out),0) && strstr(out,"hs2=siddq") && !hs2_writes);
    setup_hs2(4096);
    hs2_phy[0x64/4] = 4;
    assert(bsp_usb_hs2(out,sizeof(out),0) && strstr(out,"no-forced-suspend") && !hs2_writes);
    setup_hs2(4096);
    assert(bsp_usb_hs2(out,sizeof(out),0) && strstr(out,"armed=1"));
    hs2_phy[0x64/4] = 4;
    assert(bsp_usb_hs2(out,sizeof(out),1) && strstr(out,"hs2=changed") && !hs2_writes);
    setup_hs2(4096);
    assert(bsp_usb_hs2(out,sizeof(out),0));
    elapsed_ms += 60001;
    assert(bsp_usb_port_status(out,sizeof(out)) && strstr(out,"hs2=expired"));
    assert(bsp_usb_hs2(out,sizeof(out),1) && !hs2_writes && hs2_reads == 20);
    setup_hs2(4096);
    assert(bsp_usb_hs2(out,sizeof(out),0));
    sticky_hs2 = 1;
    assert(bsp_usb_hs2(out,sizeof(out),1) && strstr(out,"outcome=failed") && hs2_writes == 1);
    setup();
    assert(!bsp_usb_init() && bsp_usb_hs2(out,sizeof(out),0) && !hs2_maps);
}

static void test_fs3_recovery(void) {
    setup_hs2(16384);
    fs3_sim = 1;
    uint32_t *sc = &regs[0][(0x20 + XHCI_PORTSC(3))/4];
    *sc = 0x603 | PORTSC_PRC;
    _xhcs[0].fs3.next_request = 0; /* exercise direct reset timing first */
    unsigned writes = reg_writes;
    assert(bsp_usb_root_port_reset(3) == BSP_USB_SPEED_FULL);
    assert(reg_writes == writes + 3 && fs3_resets == 1 && !fs3_long);
    fs3_stuck = 1;
    assert(bsp_usb_root_port_reset(3) < 0);
    fs3_stuck = 0;
    unsigned unstable[] = {0x602, 0x601, 0xe03, 0x603 | PORTSC_CSC,
                            0x603 | PORTSC_PR, 0x603 | PORTSC_PEC};
    for (unsigned i = 0; i < sizeof unstable / sizeof *unstable; i++) {
        *sc = 0x603;
        fs3_after = unstable[i];
        assert(bsp_usb_root_port_reset(3) < 0 && *sc == fs3_after);
    }
    fs3_after = 0;
    *sc = 0x603;
    fs3_cc = CC_TX_ERR;
    const char *expected[] = {"ep0=setup", "ep0=data", "ep0=status"};
    for (unsigned i = 0; i < 3; ++i) {
        assert(!bsp_usb_device_attach(3, BSP_USB_SPEED_FULL, NULL, 0));
        assert(bsp_usb_root_port_reset(3) == BSP_USB_SPEED_FULL);
        assert(fs3_long == i+1);
        fs3_error = i + 1;
        assert(!bsp_usb_device_attach(3, BSP_USB_SPEED_FULL, NULL, 0));
        char report[4096];
        assert(bsp_usb_port_status(report, sizeof report) < sizeof report - 1);
        assert(strstr(report, expected[i]) && strstr(report, "residue=23") &&
                strstr(report, "desc_cc=4") && strstr(report, "root=10 "));
        assert(!_xhcs[0].slot_dev[1]);
    }
}

static void test_fs3(void) {
    char report[4096];
    setup_hs2(16384);
    assert(_xhcs[0].fs3.enabled);
    regs[0][(0x20 + XHCI_PORTSC(3))/4] = 0x603;
    fs3_sim = 1;
    fs3_cc = CC_TX_ERR;
    xhci_fs_diag_t *d = &_xhcs[0].fs3;
    assert(!bsp_usb_device_attach(7, BSP_USB_SPEED_FULL, NULL, 0));
    assert(!bsp_usb_device_attach(2, BSP_USB_SPEED_FULL, NULL, 0));
    assert(!bsp_usb_device_attach(3, BSP_USB_SPEED_HIGH, NULL, 0));
    assert(d->next_request == 8 && !d->stage && !fs3_bsr);
    xhci_port_take_changes(&_xhcs[0]);
    fs3_mps = 13; /* reject invalid bMaxPacketSize0 */
    assert(!bsp_usb_device_attach(3, BSP_USB_SPEED_FULL, NULL, 0));
    assert(fs3_bsr == 1 && !fs3_resets && !d->next_request && !_xhcs[0].slot_dev[1]);
    assert(!bsp_usb_device_attach(3, BSP_USB_SPEED_FULL, NULL, 0));
    assert(d->direct_cc == 4 && d->next_request == 64);
    fs3_mps = 32;
    bsp_usb_dev_t *dev = bsp_usb_device_attach(3, BSP_USB_SPEED_FULL, NULL, 0);
    assert(dev && dev->xdev.mps0 == 32 && d->bytes == 18 && d->addr_cc == 1);
    assert(fs3_bsr == 2 && fs3_resets == 1 && fs3_address == 1 && !d->next_request);
    assert(fs3_long == 1 && !d->desc_error && !d->desc_residue);
    unsigned writes = reg_writes;
    assert(bsp_usb_port_status(report,sizeof(report)) && strstr(report,"fs3=ok-bsr"));
    assert(strstr(report,"direct_cc=4") && strstr(report,"bytes=18 mps=32 addr_cc=1"));
    assert(reg_writes == writes);
    bsp_usb_device_detach(dev);
    assert(!bsp_usb_device_attach(3, BSP_USB_SPEED_FULL, NULL, 0));
    regs[0][(0x20 + XHCI_PORTSC(3))/4] = 0x2a0;
    xhci_port_take_changes(&_xhcs[0]);
    assert(d->next_request == 8);
    fs3_short = 1;
    assert(!bsp_usb_device_attach(3, BSP_USB_SPEED_FULL, NULL, 0));
    assert(d->bytes == 7 && !strcmp(d->stage8, "invalid-header"));
    fs3_cc = CC_STALL;
    assert(!bsp_usb_device_attach(3, BSP_USB_SPEED_FULL, NULL, 0) && !d->next_request);
    setup();
    assert(!bsp_usb_init() && !_xhcs[0].fs3.enabled);
}

static void test_rvn_fs8(void) {
    setup_hs2(16384);
    xhci_hc_t *hc = &_xhcs[0];
    xhci_fs_diag_t *d = &hc->fs3;
    uint32_t *sc = &regs[0][(0x20 + XHCI_PORTSC(3))/4];
    *sc = 0x603;
    fs3_sim = 1;
    fs3_cc = CC_TX_ERR;
    fs3_error = 1;
    /* Retry sequence: 8, direct, 64, direct, 8. */
    for (unsigned n = 0; n < 4; ++n) {
        assert(!bsp_usb_device_attach(3, BSP_USB_SPEED_FULL, NULL, 0));
        assert(!hc->slot_dev[1] && !hc->dcbaa[1]);
        assert(d->attempts8 == 1 && d->cc8 == CC_TX_ERR && !strcmp(d->stage8, "setup"));
        if (n == 1) assert(d->next_request == 64);
    }
    assert(d->next_request == 8 && d->last_request == 64 && d->direct_attempts == 2);
    fs3_error = 0;
    fs3_bad_type = 1;
    assert(!bsp_usb_device_attach(3, BSP_USB_SPEED_FULL, NULL, 0));
    assert(!strcmp(d->stage8, "invalid-header") && !fs3_resets);
    assert(!bsp_usb_device_attach(3, BSP_USB_SPEED_FULL, NULL, 0));
    assert(d->next_request == 64);
    /* Reattachment preempts even a pending 64-byte retry. */
    *sc |= PORTSC_CSC;
    assert(xhci_port_take_changes(hc) & 4);
    assert(d->next_request == 8);
    fs3_bad_type = 0;
    bsp_usb_dev_t *dev = bsp_usb_device_attach(3, BSP_USB_SPEED_FULL, NULL, 0);
    assert(dev && dev->xdev.mps0 == 8 && d->bytes == 8 && d->addr_cc == CC_SUCCESS);
    assert(fs3_address == 1 && fs3_resets == 1 && fs3_long == 1);
    char report[4096];
    assert(bsp_usb_port_status(report,sizeof report) < sizeof report - 1);
    assert(strstr(report, "request=8 next=0 bsr8=3 stage8=ok cc8=1") && strstr(report, "root=10 "));
    bsp_usb_device_detach(dev);
}

static void setup_bcr(void) {
    setup_mp_clocks();
    reset_marker = "gaokun3-hs2-reset-v1\n";
#ifdef GK_RVN_MP7
    guctl_writes = guctl_fault = 0;
#if GK_RVN_PHYC8
    x0_writes = drop_x0_restore = 0;
#endif
    regs[0][DWC3_GUCTL/4] = 0x5101;
    hs2_phy[0x80/4] = hs2_mirror(0x39);
    hs2_phy[0x84/4] = hs2_mirror(0xf5);
#endif
    static const uint8_t known[] = {1,0,0,0x8c,0x3b,0xc1,1,6,0,2};
    for (unsigned i = 0; i < 10; i++) hs2_phy[hs2_off[i]/4] = hs2_mirror(known[i]);
    for (unsigned i = 0; i < 4; i++) *gcc_reg(MP_REF(i)) = 1;
    *gcc_reg(MP_BLOCK + 4) = 0xf822f000;
    *gcc_reg(MP_BLOCK + 0x10) = 0x221;
    *gcc_reg(MP_BLOCK + 0x18) = *gcc_reg(MP_BLOCK + 0x3c) = 1;
    *gcc_reg(MP_BLOCK + 0x84) = *gcc_reg(MP_BLOCK + 0x88) = 1;
    *gcc_reg(MP_BLOCK + 0x24) = 0x105;
    regs[0][DWC3_GSNPSID/4] = 0x33313130;
    regs[0][DWC3_GCTL/4] = 0x101005;
    regs[0][DWC3_GUSB2PHYCFG/4 + 2] = 0x102540;
    const char *names[] = {"ldod10","ldod9","ldoc8","ldod2","smpb12"};
    unsigned values[] = {0x41200,0x41100,0x42b00,0x41d00,0x40100};
    memset(database, 0, sizeof database);
    database[1] = 0x0c0330db; database[2] = 4; database[3] = 5 << 16;
    for (unsigned i = 0; i < 5; i++) {
        memcpy(database + 36 + i*6, names[i], strlen(names[i]));
        database[40 + i*6] = values[i];
    }
}

static void test_bcr(void) {
    char buf[4096];
    setup_bcr(); reset_marker = "bad";
    assert(!bsp_usb_init() && bsp_usb_hs2(buf, sizeof buf, 2) && strstr(buf,"disabled"));
    assert(!hs2_maps && !bcr_writes);
    setup_bcr(); assert(!bsp_usb_init());
    assert(bsp_usb_port_status(buf, sizeof buf) && strstr(buf, "hs2-reset=pending"));
    assert(!hs2_maps && !bcr_writes);
    assert(strstr(buf, "hs2-reset=pending bcr=0 step=0 writes=0 release=0\n"));
    uint32_t other[2][0x10000 / 4];
    memcpy(other, regs + 1, sizeof other);
    unsigned used = _hc_dma_used[0];
    _xhc_irq_registered[0] = true;
    arrival = 3;
    uint32_t *ring = _xhcs[0].evt;
    assert(!xhci_mp_set_run(&_xhcs[1], false) && !xhci_mp_set_run(&_xhcs[2], false));
    assert(bsp_usb_hs2(buf, sizeof buf, 2) && strstr(buf, "hs2-reset=ok"));
    _xhc_irq_registered[0] = false;
    assert(bcr_writes == 2 && hs2_writes == PHY_STEPS && !gcc_writes && mp_resets == 1);
    assert(strstr(buf, "hc0-hcrst=ok cmd=0 sts=1 cfg2=102540 susphy=4"));
#ifdef GK_RVN_MP7
    assert(guctl_writes == 1 && strstr(buf, "mp7 guctl=ok/5101/25101"));
    assert(dwc3_hs2_reset_report(&_hs2_reset,buf,1024) < 1023);
#if GK_RVN_PHYC8
    assert(x0_writes == 2 && strstr(buf, "phyc8 x0_default=63636363 x0_read=67676767 x0_final=67676767"));
#else
    assert(!strstr(buf, "phyc8") && hs2_phy[0x6c/4] == hs2_mirror(0x63));
#endif
    assert(bsp_usb_port_status(buf,sizeof buf) < sizeof buf - 1 && strstr(buf, "root=10 "));
#endif
    assert(!memcmp(other, regs + 1, sizeof other));
    xhci_hc_t *hc = &_xhcs[0];
    assert(_hc_dma_used[0] == used && hc->port_change == 4 && hc->history[2].rises == 1);
    assert((xhci_port_status(hc,1) & PORTSC_PP) && get32(hc->op + XHCI_CONFIG) == hc->max_slots);
    assert(r64(hc->op + XHCI_DCBAAP) == hc->dcbaa_phys);
    assert(r64(hc->op + XHCI_CRCR) == (hc->cmd_phys | 1));
    assert(r64(hc->rt + XHCI_IR0_ERSTBA) == hc->erst_phys);
    assert(r64(hc->rt + XHCI_IR0_ERDP) == (hc->evt_phys | ERDP_EHB));
    assert(get32(hc->rt + XHCI_IR0_ERSTSZ) == 1);
    assert(get32(hc->rt + XHCI_IR0_IMAN) & XHCI_IR0_IMAN_IE);
    unsigned baseline = reg_writes;
    assert(strstr(buf,"hc0-order halt=1 run=1") && _xhcs[0].evt == ring);
    assert(regs[0][0x20/4] == 1 && !regs[0][0x24/4]);
    assert(hs2_phy[0x54/4] == 0x88888888 && !hs2_phy[0x94/4] && !hs2_phy[0x50/4]);
    assert(bsp_usb_hs2(buf, sizeof buf, 2) && bcr_writes == 2 && hs2_writes == PHY_STEPS);
    assert(reg_writes == baseline && mp_resets == 1);
    setup_bcr(); assert(!bsp_usb_init()); arrival = 4;
    assert(bsp_usb_hs2(buf,sizeof buf,2) && strstr(buf,"hc0-hcrst=skipped") && !mp_resets);
    assert(_hs2_reset.resumed && bsp_usb_root_port_connected(4));
    for (unsigned i=0; i<2; ++i) {
        setup_bcr(); assert(!bsp_usb_init());
        if (i) bad_cfg = 1;
        else stuck_reset = 0;
        assert(bsp_usb_hs2(buf,sizeof buf,2) && mp_resets == 1 && !_hs2_reset.resumed);
        assert(strstr(buf, i ? "hc0-hcrst=restore" : "hc0-hcrst=failed"));
        assert(!hc->present && hc->failed && bsp_usb_root_port_connected(7));
        assert(!memcmp(other, regs + 1, sizeof other));
    }
    setup_bcr(); assert(!bsp_usb_init()); connect_at_halt = 1;
    assert(bsp_usb_hs2(buf,sizeof buf,2) && strstr(buf, "halt-busy") && !bcr_writes);
    assert(strstr(buf, "hc0-order halt=1 run=1") && bsp_usb_root_port_connected(3));
    for (int i = 0; i < 2; i++) {
        setup_bcr(); assert(!bsp_usb_init());
        block_halt = !i;
        block_run = i;
        assert(bsp_usb_hs2(buf,sizeof buf,2) && strstr(buf, i ? "hs2-reset=resume" : "hs2-reset=halt "));
        assert(hs2_writes == PHY_STEPS*i && bcr_writes == 2*i);
        assert(_xhcs[0].failed && !_xhcs[0].present && bsp_usb_root_port_count() == 10);
        int port = 0;
        assert(!flat_to_xhc(3, &port));
        assert(flat_to_xhc(7, &port) == &_xhcs[1] && port == 1);
        assert(flat_to_xhc(9, &port) == &_xhcs[2] && port == 1);
    }
    setup_bcr(); assert(!bsp_usb_init()); _xhcs[0].cmd_enq++;
    assert(bsp_usb_hs2(buf,sizeof buf,2) && !hs2_maps && !bcr_writes);
    setup_bcr(); assert(!bsp_usb_init()); _xhcs[0].dcbaa[1] = 1;
    assert(bsp_usb_hs2(buf,sizeof buf,2) && !hs2_maps && !bcr_writes);
    setup_bcr(); assert(!bsp_usb_init()); _xhcs[0].history[2].psc_events++;
    assert(bsp_usb_hs2(buf,sizeof buf,2) && !hs2_maps && !bcr_writes);
    setup_bcr(); assert(!bsp_usb_init()); database[40]++;
    assert(bsp_usb_hs2(buf,sizeof buf,2) && !hs2_maps && !bcr_writes);
    setup_bcr(); assert(!bsp_usb_init()); hs2_phy[0x54/4]++;
    assert(bsp_usb_hs2(buf,sizeof buf,2) && !bcr_writes);
    for (unsigned i = 1; i <= 2; i++) {
        setup_bcr(); assert(!bsp_usb_init()); bcr_fail = i;
        assert(bsp_usb_hs2(buf,sizeof buf,2) && bcr_writes == 2 && !hs2_writes);
    }
    setup_bcr(); assert(!bsp_usb_init()); fail_step = PHY_STEPS - 3;
    assert(bsp_usb_hs2(buf,sizeof buf,2) && strstr(buf, "release=1"));
    assert(strstr(buf,"hc0-order halt=1 run=1") && !mp_resets);
    assert(!hs2_phy[0x50/4] && !hs2_phy[0x94/4] && hs2_phy[0x64/4] == 0x06060606);
}

#ifdef GK_RVN_MP7
static void test_mp7_wait(void) {
    setup_hs2(16384);
    xhci_hc_t *hc = &_xhcs[0];
    xhci_fs_diag_t *d = &hc->fs3;
    uint32_t *sc = &regs[0][(0x20 + XHCI_PORTSC(3))/4];
    *sc = 0x603;
    fs3_sim = 1;
    fs3_cc = CC_TX_ERR;
    no_event = 1;
    stop_code = 26;
    char buf[4096];
    const unsigned delays[] = {0,2000,4000,8000,8000};
    for (unsigned i=0; i<5; i++) {
        if (i) {
            assert(!bsp_usb_device_attach(3, BSP_USB_SPEED_FULL, NULL, 0));
            assert(d->direct_cc == CC_TX_ERR);
        }
        assert(!bsp_usb_device_attach(3, BSP_USB_SPEED_FULL, NULL, 0));
        assert(!d->desc_cc && !d->cc8 && d->timeouts == i+1 && d->recoveries == i+1);
        assert(!strcmp(d->stage8,"timeout") && !strcmp(d->wait_result,"timeout"));
        assert(d->recovery_cc == 26 && d->recovery_residue == 8 && !d->desc_residue);
        assert(d->recovery_cmd_cc == 1 && d->dequeue_cc == 1);
        assert(!bsp_usb_root_port_deferred(7) && !bsp_usb_root_port_deferred(1));
        if (!i) {
            assert(!bsp_usb_root_port_deferred(3));
            continue;
        }
        assert(d->retry_ms == elapsed_ms + delays[i]);
        unsigned writes = reg_writes;
        uint64_t start = elapsed_ms;
        assert(bsp_usb_root_port_deferred(3));
        assert(writes == reg_writes && start == elapsed_ms && bsp_usb_root_port_connected(3));
        if (i<4) {
            elapsed_ms = d->retry_ms;
            assert(!bsp_usb_root_port_deferred(3));
        }
    }
    assert(bsp_usb_port_status(buf,sizeof buf) < sizeof buf - 1);
    assert(strstr(buf,"fs3-wait=timeout timeout=5 fatal=0 recoveries=5 recover_cc=26"));
    assert(strstr(buf,"recover_ep0=setup recover_residue=8") && strstr(buf,"root=10 "));
    *sc |= PORTSC_CSC;
    xhci_port_take_changes(hc);
    assert(bsp_usb_root_port_deferred(3));
    *sc = 0x2a0;
    xhci_port_take_changes(hc);
    assert(!bsp_usb_root_port_deferred(3) && !d->streak && d->next_request == 8);
    *sc = 0x603;
    no_event = 0;
    fs3_error = 1;
    assert(!bsp_usb_device_attach(3, BSP_USB_SPEED_FULL, NULL, 0));
    assert(!strcmp(d->wait_result,"event") && d->desc_cc == CC_TX_ERR && !d->recovery_cc);
    assert(!d->streak && d->timeouts == 5 && !bsp_usb_root_port_deferred(3));
    setup_hs2(16384);
    *sc = 0x603;
    fs3_sim = 1;
    no_event = 2;
    assert(!bsp_usb_device_attach(3, BSP_USB_SPEED_FULL, NULL, 0));
    assert(hc->failed && !strcmp(d->wait_result,"fatal") && d->fatals == 1);
    assert(!d->desc_cc && !d->timeouts && !d->recoveries && !d->retry_ms);
    assert(bsp_usb_port_status(buf,sizeof buf) && strstr(buf, "fs3-wait=fatal"));
    assert(strstr(buf,"root=10 "));
}

static void test_mp7(void) {
    char buf[1024];
    for (unsigned i = 0; i < sizeof mp7_extra; i++) {
        setup_bcr(); assert(!bsp_usb_init());
        hs2_phy[mp7_extra[i]/4] = i & 1 ? ~0u : 0x1234;
        assert(bsp_usb_hs2(buf,sizeof buf,2) && strstr(buf, "mp7-preflight"));
        assert(!hs2_writes && !bcr_writes && !guctl_writes && _hs2_reset.resumed);
    }
#if GK_RVN_PHYC8
    const unsigned faults[] = {8,9,10,11,12,15,16,18,19,22,23,24,25};
#else
    const unsigned faults[] = {8,9,10,11,14,15,17,18,21,22,23,24};
#endif
    for (unsigned i=0; i < sizeof faults/sizeof faults[0]; i++) {
        setup_bcr(); assert(!bsp_usb_init()); fail_step = faults[i];
        assert(bsp_usb_hs2(buf,sizeof buf,2) && strstr(buf, "hs2-reset=write"));
        assert(!guctl_writes && !mp_resets && _hs2_reset.resumed && !_hs2_reset.restore_failed);
        for (unsigned j=0; j<4; j++) assert(!hs2_phy[mp7_extra[j]/4]);
        assert(hs2_phy[0x84/4] == hs2_mirror(0xf5) && hs2_phy[0x80/4] == hs2_mirror(0x39));
        assert(!hs2_phy[0x50/4] && !hs2_phy[0x94/4] && hs2_phy[0x64/4] == hs2_mirror(6));
    }
#if GK_RVN_PHYC8
    /* Nonzero baseline, failed override, later failure, dropped restore. */
    for (unsigned n=0; n<3; n++) {
        setup_bcr(); assert(!bsp_usb_init());
        hs2_phy[0x6c/4] = hs2_mirror(0x21);
        fail_step = n == 1 ? 22 : 12;
        drop_x0_restore = n == 2;
        assert(bsp_usb_hs2(buf,sizeof buf,2) && strstr(buf, "hs2-reset=write"));
        assert(!_hs2_reset.restore_failed == !drop_x0_restore);
        assert(x0_writes == 3 && _hs2_reset.resumed && !guctl_writes && !mp_resets);
        assert(_hs2_reset.x0_default == hs2_mirror(0x63));
        assert(_hs2_reset.x0_read == hs2_mirror(n == 1 ? 0x67 : 0x63));
        assert(hs2_phy[0x6c/4] == hs2_mirror(drop_x0_restore ? 0x63 : 0x21));
        assert((drop_x0_restore ? _hs2_reset.restore_failed : _hs2_reset.restored) & (1u << HS_X0));
    }
#endif
    setup_bcr(); assert(!bsp_usb_init()); guctl_fault = 1;
    assert(bsp_usb_hs2(buf,sizeof buf,2) && strstr(buf,"mp7 guctl=reverted/5101/5100"));
    assert(guctl_writes == 2 && _hs2_reset.resumed);
    const uint32_t guarded[] = {0,~0u,0x25101};
    for (unsigned i=0; i<3; i++) {
        setup_bcr(); assert(!bsp_usb_init());
        regs[0][DWC3_GUCTL/4] = guarded[i];
        assert(bsp_usb_hs2(buf,sizeof buf,2) && strstr(buf, i==2 ? "guctl=existing" : "guctl=invalid"));
        assert(!guctl_writes && _hs2_reset.resumed);
    }
}
#endif

int main(void) {
#ifdef GK_RVN_MP7
    test_mp7_wait();
    test_mp7();
#endif
    test_bcr();
    test_fs3_recovery();
    test_fs3();
    test_rvn_fs8();
    test_hs2();
    test_mp_clocks();
    test_mp_history();
    test_gaokun_mp();
    test_dock_keyboard();
    test_roles();
    test_controllers();
    test_missing_controller();
    puts("QCOM8GEN3 Gaokun3 HS2 probe/recovery, MP, read-only ports, Type-C dock keyboard replug, roles, three controllers, DMA isolation and port routing passed");
    return 0;
}
