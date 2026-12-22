/* Real probe, solver, frame validation, transport and recovery state machine.
 * Simulate the SPI controller and route, not the ownership decisions. */
#define SENSOR_REPORT_TEST
#include "sensor_test.c"
#define GAOKUN_TOUCH_HW_H
#define slog(...) ((void)0)
static uint64_t hw_time(void) { return now/1000; }
#include "../himax_native_transport.c"

static const char *scenario;
#define CASE(name) (!strcmp(scenario,name))
static himax_dev_t device = {.reset = reset, .delay_us = delay};
static unsigned attach, detach, real_dma, real_fifo, first_wire, guard_calls;
const char *lab_driver_guard(void) {
    guard_calls++;
    if (CASE("blocked") || (CASE("blocked-recovery") && guard_calls == 2)) return "desktop-node";
    return NULL;
}

himax_dev_t *gaokun_himax_dev(void) { return &device; }
int gaokun_himax_open_native_pins(void) { return 1; }
void gaokun_himax_set_xfer(int (*fn)(void*,const uint8_t*,uint8_t*,size_t),void *ctx) {
    device.bus = (himax_bus_t){fn, ctx};
}
int q8b_spi_open(q8b_spi_t *s,unsigned bus,unsigned hz,unsigned mode) {
    assert(!s->dma.enabled && !s->dma.faulted && bus == 60 && hz == 9600000 && mode == 3);
    s->ready = true;
    return 0;
}
int q8b_spi_transfer(q8b_spi_t *s,const void *tx,void *rx,size_t len) {
    assert(s->ready && !s->dma.faulted);
    if (first_wire) {
        assert(len == 5063 && s->dma.enabled && rx && ((const uint8_t *)tx)[1] == 0x30);
        first_wire = 0;
    }
    if (len == 5063) {
        if (s->dma.enabled) {
            assert(real_fifo && resets == 1);
            real_dma++;
            if (CASE("poisoned") && real_dma == 2) {
                s->ready = false;
                s->dma.faulted = true;
                return -1;
            }
        } else real_fifo++;
    }
    return transfer(NULL,tx,rx,len);
}
int q8b_platform_enable(q8b_spi_t *s) { (void)s; assert(0); return -1; }
int q8b_platform_enable_smmu(q8b_spi_t *s) {
    assert(!s->dma.enabled && !s->dma.faulted);
    attach++;
    assert(real_fifo >= 3 && real_fifo >= attach);
    if (CASE("fallback")) return -35;
    if (CASE("setup-failed")) { s->dma.faulted = true; return -8; }
    first_wire = 1;
    s->dma.enabled = true;
    now += 100000;
    return 0;
}
int q8b_platform_disable_smmu(q8b_spi_t *s) {
    assert(s->dma.enabled && !s->dma.faulted && detach < attach);
    detach++;
    if (CASE("manual-stuck")) return -2;
    if (CASE("detach-failed")) return -2;
    s->dma.enabled = false;
    return 0;
}
int q8b_smmu_status(char *buf,unsigned size) { return snprintf(buf,size,"smmu=mock"); }

static void exercise_manual(void) {
    gaokun_himax_manual_reports();
    gaokun_himax_init();
    assert(gaokun_himax_start_dma(NULL) && gaokun_himax_stop_dma());
    for (unsigned i=0;i<32;i++) step();
    assert(real_fifo == 33 && !attach && !real_dma && !dma_requested && !enable_pending);
    const char *bad[] = {"","0","01","1025","-1","1.5","3x","9999999999"};
    for (unsigned i=0;i<sizeof(bad)/sizeof(*bad);i++)
        assert(gaokun_himax_start_dma(bad[i]));
    if (CASE("manual-stop")) {
        assert(!gaokun_himax_start_dma(NULL));
        step(); step();
        assert(real_dma == 1 && !gaokun_himax_stop_dma() && gaokun_himax_stop_dma());
        step();
        assert(phase == STOPPED && !gaokun_himax_dma_active() && detach == 1);
        assert(gaokun_himax_start_dma(NULL));
        return;
    }
    assert(!gaokun_himax_start_dma("32") && gaokun_himax_start_dma(NULL));
    assert(!attach && !dma_requested && phase == START_QUEUED);
    step();
    assert(!attach && phase == START_QUEUED && !real_dma);
    for (unsigned i=0;i<31;i++) step();
    assert(real_dma == 31 && !detach && gaokun_himax_queue_recovery());
    if (CASE("manual-torn")) corrupt = true;
    step();
    corrupt = false;
    assert(detach == 1 && real_dma == 32);
    if (CASE("manual-stuck")) {
        assert(gaokun_himax_isolated() && gaokun_himax_start_dma(NULL));
        step();
        assert(attach == 1 && detach == 1 && real_dma == 32);
        return;
    }
    assert(phase == CHECK_FIFO && !gaokun_himax_dma_active());
    step();
    assert(phase == BURST_DONE && real_dma == 32 && session_reports == 32);
    assert(session_valid == (CASE("manual-torn") ? 31U : 32U));
    assert(gaokun_himax_start_dma("32") && !gaokun_himax_start_dma(NULL) && guard_calls == 1);
    step(); step();
    assert(phase == RUNNING && attach == 2 && session_valid == 1);
    assert(!gaokun_himax_queue_recovery());
    step(); step();
    assert(recovery == RECOVERED && attach == 3 && detach == 2);
    assert(!gaokun_himax_stop_dma());
    step();
    assert(!gaokun_himax_dma_active() && phase == STOPPED && detach == 3);
    assert(gaokun_himax_start_dma(NULL) && resets == 1);
}

int main(int argc,char **argv) {
    assert(argc == 2);
    scenario = argv[1];
    report[0] = HIMAX_STREAM_MARKER;
    for (unsigned i=0;i<HIMAX_PIXELS;i++) report[i+2]=0x8000;
    if (!strncmp(scenario,"manual-",7)) {
        exercise_manual();
        printf("Verified report transport %s passed\n",scenario);
        return 0;
    }
    if (CASE("production") || CASE("production-test")) {
        gaokun_himax_request_reports(CASE("production-test"));
        gaokun_himax_init();
        step();
        assert(gaokun_himax_start_dma(NULL) && gaokun_himax_start_dma("32"));
        assert(gaokun_himax_queue_recovery());
        step(); step();
        char status[1800];
        gaokun_himax_transport_status(status,sizeof(status));
        assert(strstr(status,"dma_blocked=production-quarantine"));
        assert(!guard_calls && !attach && real_fifo == 4 && !real_dma);
        printf("Production FIFO %s passed\n",scenario);
        return 0;
    }
    gaokun_himax_manual_reports();
    assert(gaokun_himax_start_dma(NULL) && gaokun_himax_stop_dma());
    gaokun_himax_init();
    assert(!attach && !reads && gaokun_himax_queue_recovery());
    step();
    assert(!attach && !real_dma && resets == 1 && first_fifo_us && real_fifo == 2);
    assert(!gaokun_himax_start_dma(NULL) && !guard_calls);
    step();
    assert(!attach && real_fifo == 3 && !real_dma);
    step();
    if (CASE("blocked")) {
        assert(!attach && guard_calls == 1 && phase == MANUAL_FAILED);
        assert(!strcmp(blocked,"desktop-node") && gaokun_himax_start_dma(NULL));
        step();
        assert(!real_dma && real_fifo == 5 && !gaokun_himax_isolated());
        return 0;
    }
    assert(attach == 1 && resets == 1);
    if (CASE("blocked-recovery")) {
        assert(!gaokun_himax_queue_recovery());
        step(); step();
        assert(guard_calls == 2 && attach == 1 && detach == 1 && recovery == FAILED);
        assert(!gaokun_himax_dma_active() && !gaokun_himax_isolated());
        return 0;
    }
    if (CASE("fallback")) {
        step();
        assert(!real_dma && real_fifo == 5 && attach == 1 && dma_fallbacks == 1);
    } else if (CASE("normal")) {
        bump(8,9);
        step();
        assert(last.count == 1 && !detach && real_dma == 2);
    } else if (CASE("recover") || CASE("detach-failed")) {
        assert(!gaokun_himax_queue_recovery() && gaokun_himax_queue_recovery());
        assert(attach == 1 && !detach && dma_valid == 1 && first_dma_us > first_fifo_us);
        step();
        if (CASE("recover")) {
            assert(detach == 1 && attach == 1 && real_fifo == 4 && recovery == VERIFY_FIFO);
            step();
            assert(recovery == RECOVERED && real_dma == 2 && dma_valid == 2 && recovery_us);
            assert(gaokun_himax_queue_recovery());
        } else assert(detach == 1 && recovery == FAILED);
    } else if (CASE("poisoned")) step();
    if (CASE("poisoned") || CASE("setup-failed") || CASE("detach-failed")) {
        assert(gaokun_himax_isolated() && !gaokun_himax_native_reopen());
        unsigned before = spi_xfers;
        step(); step();
        assert(spi_xfers == before && opens == 1 && attach == 1);
    }
    assert(resets == 1);
    printf("Verified report transport %s passed\n",scenario);
}
