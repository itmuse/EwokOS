#ifndef __QCOM8GEN3_DWC3_H
#define __QCOM8GEN3_DWC3_H

#include <ewoksys/ewokdef.h>

/* Take over a firmware-powered USB-C DWC3 core in the board's host mode.
 * base covers the core's xHCI, global and device register apertures. */
int dwc3_host_prepare(int id, ewokos_addr_t base);

typedef struct {
    const char *result;
    uint64_t armed_ms;
    unsigned writes, sampled, cached;
    uint32_t before[10], after[10];
} dwc3_hs2_t;

typedef struct {
    const char *reason;
    unsigned consumed, bcr, step, writes, release, halted, resumed;
#ifdef GK_RVN_MP7
    uint32_t post[16], final[16];
    uint32_t guctl_before, guctl_after;
    const char *guctl_result;
    unsigned restored, restore_failed;
#if GK_RVN_PHYC8
    uint32_t x0_default, x0_read;
#endif
#else
    uint32_t post[10], final[10];
#endif
    const char *reset_stage;
    uint32_t cmd, status, cfg2;
    unsigned susphy;
} dwc3_hs2_reset_t;

int dwc3_hs2_reset_gate(void);
int dwc3_mp_after_reset(dwc3_hs2_reset_t *s, ewokos_addr_t base);
void dwc3_hs2_reset_once(dwc3_hs2_reset_t *s, ewokos_addr_t base,
        int (*idle)(void), int (*halt)(void));
int dwc3_hs2_reset_report(const dwc3_hs2_reset_t *s, char *buf, int size);

/* SC8280XP fixed-host core, four USB2 and two USB3 ports. */
typedef struct {
    const char *stage, *source;
    unsigned before, after, skipped;
    const char *clock_stage;
    uint32_t gdsc, master, utmi, ref_before[4], ref_after[4];
    unsigned reset, requested, failed, invalid;
    dwc3_hs2_t hs2;
} dwc3_mp_state_t;

void dwc3_mp_prepare(ewokos_addr_t base, unsigned ports, dwc3_mp_state_t *state);
void dwc3_mp_refclk(dwc3_mp_state_t *state, int ports_idle);
void dwc3_hs2_command(dwc3_mp_state_t *mp, ewokos_addr_t base,
        int (*idle)(void), int recover);
int dwc3_hs2_report(const dwc3_hs2_t *hs, char *buf, int size);

/* Opt-in SC8280XP QMP USB3 UNI PHY bring-up for the internal MP host.
 * Linux phy-qcom-qmp-usb.c order: GCC resets/clocks, PCS power-down,
 * SerDes, pipe clock, TX/RX/PCS tables, deassert SW_RESET, start, poll
 * PHYSTATUS. Only runs for a matched Gaokun3 board with /etc/gaokun3-qmp;
 * the controller is still owned by the normal xHCI path afterwards. */
#ifdef GK_RVN_QMP
typedef struct {
    const char *stage, *source;
    ewokos_addr_t base[2];
    unsigned mapped;
    uint32_t pcs_before[2], pcs_after[2], status[2], gusb3pipe[2];
    unsigned clk_fail, rst_fail, phy_fail, ok;
} dwc3_qmp_t;

void dwc3_qmp_init(dwc3_qmp_t *q, ewokos_addr_t base);
void dwc3_qmp_post_reset(dwc3_qmp_t *q, ewokos_addr_t base);
int dwc3_qmp_report(const dwc3_qmp_t *q, char *buf, int size);
#endif
#endif
