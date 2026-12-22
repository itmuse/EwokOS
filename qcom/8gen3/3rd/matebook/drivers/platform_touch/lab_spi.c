/* Single-shot probes plus a gated, bounded, non-IPC burst worker. Only the
 * separate panel-init command may reset the panel, once. Reboot after any failed cleanup. */
#ifndef Q8B_LAB_OFFLINE
#error Offline maintenance build only
#endif
#include "lab_ops.h"
#include "touch_channel.h"
#include "gaokun_hw.h"
#include "q8b_spi.h"
#include "q8b_smmu.h"
#include "himax_protocol.h"
#include "himax_gpio.h"
#include "himax_fifo.h"
#include "lab_trace.h"
#include <string.h>
#ifndef Q8B_LAB_TEST
#include <ewoksys/interrupt.h>
#include <ewoksys/proc.h>
#endif

#define LAB_IRQ 639U
static q8b_spi_t engine;
static int use_irq, owner;
static uint64_t first_irq_at, completed_at, wait_at;
static unsigned interrupts, sleeps;
static volatile unsigned storm;
static uint8_t report[HIMAX_BUS_R_HLEN + HIMAX_REPORT_BYTES];

/* Same DMA submission, length checks and quarantine as production. The
 * polling stage keeps SE_IRQ_EN masked even after descriptor submission. */
static void lab_write(uintptr_t base, unsigned offset, uint32_t value) {
    hw_wr(base, offset, offset == 0xe1c && !use_irq ? 0 : value);
}
#define hw_wr lab_write
#include "q8b_dma.c"
#undef hw_wr

static void lab_handler(uint32_t irq, ewokos_addr_t data) {
    if (irq != LAB_IRQ || data != (uintptr_t)&engine) return;
    if (!interrupts++) first_irq_at = hw_time();
    if (interrupts > 8) {
        hw_wr(engine.se,SE_TOP,0);
        storm = 1;
        if (__atomic_exchange_n(&engine.dma.armed,false,__ATOMIC_ACQ_REL)) {
            __atomic_store_n(&engine.dma.done,2U,__ATOMIC_RELEASE);
            proc_wakeup_by(owner,(uintptr_t)&engine.dma.done);
        }
        return;
    }
    if (q8b_dma_irq(&engine)) {
        completed_at = hw_time();
        proc_wakeup_by(owner, (uintptr_t)&engine.dma.done);
    }
}

static int wait_one(volatile uint32_t *done, unsigned budget) {
    uint64_t start = wait_at = hw_time();
    for (unsigned i = 0; i < 64; ++i) {
        if (!use_irq && q8b_dma_irq(&engine)) completed_at = hw_time();
        if (__atomic_load_n(done, __ATOMIC_ACQUIRE)) return 0;
        uint64_t dt = hw_time() - start;
        if (dt >= budget) break;
        sleeps++;
        if (use_irq) proc_block_timeout(0, budget - (unsigned)dt);
        else usleep(500);
    }
    return -1;
}

static void checkpoint(const char *msg) {
    LAB_TRACE("SE6 %s",msg);
}

static void prepare_report(void) {
    memset(report,0,sizeof(report));
    report[0] = HIMAX_SPI_FUNCTION_READ;
    report[1] = HIMAX_AHB_ADDR_EVENT_STACK;
}

/* Never log the grid or coordinates. Sum starts at the checksum word,
 * after the two marker bytes, and includes the entire status tail. */
static void report_header(const uint8_t *frame) {
    unsigned any = 0, all = 255;
    for (unsigned i = 0; i < HIMAX_REPORT_BYTES; ++i) {
        any |= frame[i];
        all &= frame[i];
    }
    LAB_TRACE("payload=%u header=%02x%02x%02x%02x sum=%04x zero=%d ff=%d",
        HIMAX_REPORT_BYTES,frame[0],frame[1],frame[2],frame[3],
        himax_frame_checksum_sum(frame,HIMAX_REPORT_BYTES),!any,all == 255);
}

/* Production probe_panel startup path only. No fallback reset, flash
 * programming, legacy length probe, SMMU operation or IRQ binding. */
static int panel_init(void) {
    static uint16_t words[HIMAX_STREAM_BYTES / 2];
    uint8_t *frame = (uint8_t *)words;
    static himax_fifo_t fifo;
    fifo = (himax_fifo_t){ .transfer = himax_fifo_q8b_spi, .spictx = &engine, .ready = 1 };
    himax_bus_t bus = himax_fifo_attach(&fifo);
    gaokun_himax_set_xfer(bus.xfer,bus.ctx);
    himax_dev_t *panel = gaokun_himax_dev();
    if (!panel || !panel->reset || !panel->delay_us || lab_guard_check()) return 1;
    checkpoint("panel-init single restart_scan begin");
    uint8_t status[4];
    const uint8_t raw[4] = { HIMAX_RAW_OUT_SELECT,0,0,0 };
    if (himax_restart_scan(panel) ||
        himax_reg_read(panel,HIMAX_REG_FW_STATUS,status,4)) goto failed;
    LAB_TRACE("panel-init fw=%02x", status[0]);
    /* leave_safe_mode would request a second FW re-init. */
    if (status[0] == HIMAX_FW_STATE_SAFE_MODE) {
        checkpoint("still in safe mode, refusing another reset");
        return 1;
    }
    if (himax_reg_read(panel,HIMAX_DSRAM_RAW_OUT_SEL,status,4)) goto failed;
    if (memcmp(status,raw,4)) {
        checkpoint("restore raw selector once");
        if (himax_reg_write(panel,HIMAX_DSRAM_RAW_OUT_SEL,raw,4)) goto failed;
        panel->delay_us(panel->hw_ctx,20000);
        if (himax_reg_read(panel,HIMAX_DSRAM_RAW_OUT_SEL,status,4) ||
            memcmp(status,raw,4)) goto failed;
    }
    panel->report_bytes = HIMAX_REPORT_BYTES;
    for (unsigned i = 1; i <= 6; ++i) {
        int rc = himax_read_frame(panel,frame);
        if (rc == HIMAX_FRAME_BUS_ERROR || !dma_idle(engine.se)) goto failed;
        int valid = !rc && himax_frame_valid(frame);
        LAB_TRACE("panel-init attempt=%u stage=%s marker_checksum=%d grid=%d",
            i,panel->stage,!rc,valid);
        report_header(frame);
        if (valid) return 0;
        if (i < 6) panel->delay_us(panel->hw_ctx,20000);
    }
failed:
    LAB_TRACE("panel-init failed stage=%s spi=%s bus_errors=%u",
        panel->stage,engine.stage,panel->bus_errors);
    return 1;
}

/* A cold panel may need a reset sequence. Never issue one or install a
 * route when the known-good FIFO transport cannot verify a report. */
static int fifo_baseline(void) {
    prepare_report();
    checkpoint("FIFO read begin");
    uint64_t start = hw_time();
    int rc = q8b_spi_transfer(&engine,report,report,sizeof(report));
    uint64_t end = hw_time();
    int ok = !rc && engine.sent == sizeof(report) && engine.received == sizeof(report)
        && himax_frame_checksum_valid(report + HIMAX_BUS_R_HLEN,HIMAX_REPORT_BYTES);
    LAB_TRACE("FIFO rc=%d stage=%s tx=%u rx=%u marker_checksum=%d elapsed_us=%llu",
        rc,engine.stage,(unsigned)engine.sent,(unsigned)engine.received,ok,
        (unsigned long long)(end-start));
    if (!rc && engine.received == sizeof(report)) report_header(report + HIMAX_BUS_R_HLEN);
    return ok ? 0 : 1;
}

int lab_spi(int mode) {
    uintptr_t va;
    uint32_t iova;
    int rc = 1, bound = 0;
    char status[256];
    use_irq = mode == LAB_IRQ_MODE;
    owner = getpid();
    checkpoint("select SPI gpio174 low, IRQ input, reset released");
    if (!gaokun_himax_open_native_pins()) return 1;
    checkpoint("open without panel reset");
    if (q8b_spi_open(&engine,60,9600000,Q8B_SPI_CPHA|Q8B_SPI_CPOL)) {
        LAB_TRACE("SE6 open failed stage=%s",engine.stage ? engine.stage : "?");
        return 1;
    }
    uintptr_t se = engine.se;
    if (engine.se_pa != 0x998000 || !dma_idle(se)) return 1;
    if (mode == LAB_PANEL_INIT) return panel_init();
    if (fifo_baseline() || !dma_idle(se)) return 1;
    if (mode == LAB_FIFO) return 0;
    if (!(hw_rd(se,SE_DMA_IF)&1U) || lab_guard_check()) return 1;
    checkpoint("install isolated route");
    if (q8b_smmu_map(&va,&iova)) return 1;
    checkpoint("route installed, mask SE6 output");
    hw_wr(se,SE_TOP,0);
    if (hw_rd(se,SE_TOP)) goto cleanup;
    if (use_irq) {
        static interrupt_handler_t handler;
        handler.handler = lab_handler;
        handler.data = (uintptr_t)&engine;
        checkpoint("bind IRQ 639");
        if (sys_interrupt_setup(LAB_IRQ,&handler)) goto cleanup;
        bound = 1;
    }
    checkpoint("enable internal DMA");
    if (q8b_dma_enable(&engine,(void*)va,(void*)(va+8192U),iova,iova+8192U,wait_one)
        || !(hw_rd(se,SE_DMA)&1U) || hw_rd(se,SE_TOP)) goto cleanup;
    prepare_report();
    /* Keep logging out of the command/RX/TX sequence, ISR and wait. */
    checkpoint(use_irq ? "submit single IRQ read" : "submit single masked read");
    uint64_t begin = hw_time();
    int transfer = q8b_spi_transfer(&engine,report,report,sizeof(report));
    uint64_t end = hw_time();
    uint8_t *frame = report + HIMAX_BUS_R_HLEN;
    int valid = !transfer && himax_frame_checksum_valid(frame,HIMAX_REPORT_BYTES);
    LAB_TRACE("transfer=%d stage=%s bytes=%u tx=%u rx=%u irq_entries=%u sleeps=%u "
           "master=%x tx_irq=%x rx_irq=%x marker_checksum=%d elapsed_us=%llu wake_us=%llu",
           transfer,engine.stage,(unsigned)sizeof(report),
           transfer ? engine.dma.tx_count : (unsigned)engine.sent,
           transfer ? engine.dma.rx_count : (unsigned)engine.received,
           interrupts,sleeps,engine.dma.master,engine.dma.tx_irq,engine.dma.rx_irq,valid,
           (unsigned long long)(end-begin),
           (unsigned long long)(completed_at && end>=completed_at ? end-completed_at : 0));
    LAB_TRACE("SE6 wait_us=%llu first_irq_us=%llu complete_us=%llu pending=%x/%x/%x",
        (unsigned long long)(wait_at ? wait_at-begin : 0),
        (unsigned long long)(first_irq_at ? first_irq_at-begin : 0),
        (unsigned long long)(completed_at ? completed_at-begin : 0),
        engine.dma.pending_m,engine.dma.pending_tx,engine.dma.pending_rx);
    if (!transfer) report_header(frame);
    rc = !valid || (use_irq && !interrupts);
cleanup:
    checkpoint("mask output and sample SMMU");
    hw_wr(se,SE_TOP,0);
    if (hw_rd(se,SE_TOP)) goto retained;
    q8b_smmu_status(status,sizeof(status));
    LAB_TRACE("%s",status);
    if (bound) {
        checkpoint("unbind IRQ 639");
        if (sys_interrupt_setup(LAB_IRQ,NULL)) goto retained;
    }
    if (engine.dma.faulted || !dma_idle(se)) goto retained;
    checkpoint("disable DMA after verified idle");
    hw_wr(se,SE_DMA,hw_rd(se,SE_DMA)&~1U);
    if (hw_rd(se,SE_DMA)&1U) goto retained;
    checkpoint("detach route");
    if (q8b_smmu_unmap()) goto retained;
    checkpoint("route detached");
    return rc;
retained:
    checkpoint("cleanup incomplete, stop testing and reboot");
    return 1;
}

/* One mapping and one pair of buffers for the entire staircase. No reset,
 * IPC server, detached task or fallback transfer inside this process. */
static int burst_payload_ok(void) {
    /* Wire header length is odd. Never cast its unaligned payload to words.
     * The grid helper can probe legacy length, so check the exact sum first. */
    static uint16_t aligned[HIMAX_STREAM_BYTES/2];
    const uint8_t *payload = report + HIMAX_BUS_R_HLEN;
    if (!himax_frame_checksum_valid(payload,HIMAX_REPORT_BYTES)) return 0;
    memcpy(aligned,payload,HIMAX_REPORT_BYTES);
    return himax_frame_valid((const uint8_t *)aligned);
}

static int burst_bind(void) {
    static interrupt_handler_t handler;
    if (hw_rd(engine.se,SE_TOP) || !dma_idle(engine.se) || !q8b_smmu_valid())
        return -1;
    handler.handler = lab_handler;
    handler.data = (uintptr_t)&engine;
    use_irq = 1;
    interrupts = 0;
    int rc = sys_interrupt_setup(LAB_IRQ,&handler);
    if (rc) use_irq = 0;
    return rc;
}

static int burst_unbind(void) {
    if (hw_rd(engine.se,SE_TOP) || sys_interrupt_setup(LAB_IRQ,NULL)) return -1;
    use_irq = 0;
    return 0;
}

/* Never consume the same scan on a fast bus. Wait relative to completion,
 * including the FIFO -> DMA and polling -> IRQ boundaries. A residual
 * sleep below 200us spins in EwokOS, so round small remainders up. */
static uint64_t last_report;
static int burst_gap(void) {
    for (unsigned tries = 0; tries < 16; ++tries) {
        uint64_t now = hw_time();
        if (now < last_report) return -1;
        uint64_t age = now - last_report;
        if (age >= 10000U) return 0;
        unsigned delay = 10000U - (unsigned)age;
        usleep(delay < 1000U ? 1000U : delay);
    }
    return -1;
}

static int burst_frames(unsigned stage, unsigned count) {
    unsigned good = 0, irq_count = 0, parks = 0, attempts = 0;
    uint64_t sum = 0, peak = 0, max_wake = 0;
    const char *error = NULL;
    for (unsigned i=0; i<count; ++i) {
        if (i && !(i%64) && lab_guard_check()) { error = "owner"; break; }
        if (burst_gap()) { error = "cadence"; break; }
        if (storm || !dma_idle(engine.se) || hw_rd(engine.se,SE_TOP) ||
            !q8b_smmu_valid()) { error = "not-ready"; break; }
        prepare_report();
        interrupts = sleeps = 0;
        first_irq_at = completed_at = wait_at = 0;
        ++attempts;
        uint64_t start = hw_time();
        int rc = q8b_spi_transfer(&engine,report,report,sizeof(report));
        uint64_t end = hw_time(), elapsed = end - start;
        last_report = end;
        irq_count += interrupts;
        parks += sleeps;
        sum += elapsed;
        if (elapsed > peak) peak = elapsed;
        if (completed_at && end >= completed_at && end-completed_at > max_wake)
            max_wake = end-completed_at;
        if (storm) error = "storm";
        else if (rc) error = engine.stage ? engine.stage : "transfer";
        else if (engine.sent != sizeof(report) || engine.received != sizeof(report))
            error = "short";
        else if (!q8b_smmu_valid() || hw_rd(engine.se,SE_TOP) || !dma_idle(engine.se))
            error = "route-or-idle";
        else if (use_irq && (!interrupts || !completed_at || engine.dma.late))
            error = "missing-irq";
        else if (!burst_payload_ok()) error = "payload";
        if (error) break;
        ++good;
        if (stage == 8 && lab_publish(report+HIMAX_BUS_R_HLEN,HIMAX_REPORT_BYTES)) {
            error = "publish";
            break;
        }
        if (i && !((i+1)%128)) LAB_TRACE("burst stage=%u checked=%u",stage,good);
    }
    LAB_TRACE("burst stage=%u count=%u issued=%u marker_checksum_grid=%u irq_entries=%u "
        "parks=%u avg_us=%llu max_us=%llu wake_max_us=%llu late=%u error=%s",
        stage,count,attempts,good,irq_count,parks,
        (unsigned long long)(attempts ? sum/attempts : 0),
        (unsigned long long)peak,(unsigned long long)max_wake,
        engine.dma.late,error ? error : "none");
    if (error) LAB_TRACE("burst fault irq=%x/%x/%x pending=%x/%x/%x tx=%u rx=%u "
        "timeouts=%u errors=%u debug=%x",engine.dma.master,engine.dma.tx_irq,
        engine.dma.rx_irq,engine.dma.pending_m,engine.dma.pending_tx,engine.dma.pending_rx,
        hw_rd(engine.se,TX_CH+CH_COUNT),hw_rd(engine.se,RX_CH+CH_COUNT),
        engine.dma.timeouts,engine.dma.errors,hw_rd(engine.se,SE_DEBUG));
    return error ? 1 : 0;
}

int lab_burst(unsigned stop_stage) {
    static const char *const names[] = {
        "", "fifo", "map", "bind-unbind", "masked1", "masked32", "irq1","irq32","irq1000"
    };
    static const unsigned counts[] = {0,0,0,0,1,32,1,32,TOUCH_SAMPLE_FRAMES};
    static int entered;
    if (!stop_stage || stop_stage > 8 || entered) return 2;
    entered = 1;
    owner = getpid();
    if (owner <= 0) return 2;
    int rc = 1, mapped = 0, bound = 0, retained = 0;
    uintptr_t va = 0;
    uint32_t iova = 0;
    char status[256];
    for (unsigned s=1; s<=stop_stage; ++s) {
        LAB_TRACE("burst stage=%u %s begin pid=%d",s,names[s],owner);
        uint64_t start = hw_time();
        rc = 1;
        if (lab_guard_check()) goto stage_end;
        if (s == 1) {
            if (!gaokun_himax_open_native_pins() ||
                q8b_spi_open(&engine,60,9600000,Q8B_SPI_CPHA|Q8B_SPI_CPOL) ||
                engine.se_pa != 0x998000 || !dma_idle(engine.se) ||
                fifo_baseline() || !burst_payload_ok() || !dma_idle(engine.se))
                goto stage_end;
            last_report = hw_time();
        } else if (s == 2) {
            uintptr_t se = engine.se;
            if (!dma_idle(se) || !(hw_rd(se,SE_DMA_IF)&1U) || (hw_rd(se,SE_DMA)&1U))
                goto stage_end;
            hw_wr(se,SE_TOP,0);
            if (hw_rd(se,SE_TOP)) goto stage_end;
            int map_rc = q8b_smmu_map(&va,&iova);
            if (map_rc) {
                retained = map_rc == -2;
                goto stage_end;
            }
            mapped = 1;
            if (!va || !iova || ((va|iova)&4095U) ||
                va > UINTPTR_MAX-16383U || iova > UINT32_MAX-16383U ||
                !q8b_smmu_valid()) goto stage_end;
        } else if (s == 3) {
            if (burst_bind()) goto stage_end;
            bound = 1;
            if (burst_unbind()) { retained = 1; goto stage_end; }
            bound = 0;
            if (interrupts || !q8b_smmu_valid() || !dma_idle(engine.se)) goto stage_end;
        } else {
            if (s == 4) {
                if (!q8b_smmu_valid() ||
                    q8b_dma_enable(&engine,(void*)va,(void*)(va+8192U),
                        iova,iova+8192U,wait_one)) goto stage_end;
                engine.dma.route_ok = q8b_smmu_valid;
            }
            if (s == 6) {
                if (burst_bind()) goto stage_end;
                bound = 1;
            }
            if (burst_frames(s,counts[s])) goto stage_end;
        }
        rc = 0;
stage_end:
        q8b_smmu_status(status,sizeof(status));
        LAB_TRACE("burst stage=%u %s end rc=%d wall_us=%llu %s",s,names[s],rc,
            (unsigned long long)(hw_time()-start),status);
        if (rc) break;
    }
    if (mapped && !retained) {
        checkpoint("burst cleanup mask and unbind");
        hw_wr(engine.se,SE_TOP,0);
        if (hw_rd(engine.se,SE_TOP) || (bound && burst_unbind()) ||
            engine.dma.faulted || !dma_idle(engine.se) || !q8b_smmu_valid())
            goto quarantine;
        if (engine.dma.enabled && q8b_dma_select(&engine,true)) goto quarantine;
        checkpoint("burst cleanup unmap");
        if ((hw_rd(engine.se,SE_DMA)&1U) || !dma_idle(engine.se) ||
            !q8b_smmu_valid() || q8b_smmu_unmap()) goto quarantine;
        mapped = 0;
    }
    if (retained) goto quarantine;
    LAB_TRACE("burst cleanup complete rc=%d",rc);
    return rc;
quarantine:
    checkpoint("burst cleanup incomplete: stop and reboot");
    return 1;
}
