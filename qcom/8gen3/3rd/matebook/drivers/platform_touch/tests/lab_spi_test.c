/* Only the bus, IRQ delivery and ownership are simulated. Exercise real
 * exclusive-stage dispatch, DMA logic and Himax checksum verification. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define GAOKUN_TOUCH_HW_H
#define Q8B_LAB
#define Q8B_LAB_OFFLINE
#define Q8B_LAB_TEST
typedef uintptr_t ewokos_addr_t;
typedef struct { void (*handler)(uint32_t, uintptr_t); uintptr_t data; } interrupt_handler_t;
static uint64_t now;
static uint64_t hw_time(void) { return now; }
static uint32_t hw_rd(uintptr_t, unsigned);
static void hw_wr(uintptr_t, unsigned, uint32_t);
static int sys_interrupt_setup(uint32_t, interrupt_handler_t *);
static void proc_block_timeout(uintptr_t, uint32_t);
static void proc_wakeup_by(int, uintptr_t);
static void usleep(unsigned);
#define getpid() 23
#include "../lab_spi.c"

static const char *scenario;
#define CASE(s) (!strcmp(scenario,s))
#define BASE 0x998000
#define REG(off) regs[(off)/4]
static unsigned regs[1024], commanded, unbound, detached, wakes, activated;
static interrupt_handler_t *binding;
static uint8_t pool[16384] __attribute__((aligned(4096)));

static unsigned pins, fifo, mapped, burst, guards, published, binds;
static uint64_t previous_completion;
static void good_payload(uint8_t *p) {
    memset(p,0,HIMAX_REPORT_BYTES);
    p[0]=0x5a; p[1]=0xa5;
    for (unsigned i=0;i<HIMAX_PIXELS;i++) p[5+i*2]=0x80;
}
int lab_publish(const uint8_t *p, unsigned n) {
    assert(n == HIMAX_REPORT_BYTES && himax_frame_checksum_valid(p,n));
    assert(mapped && binding && !REG(SE_TOP) && commanded == 67 + published);
    ++published;
    return CASE("burst-publish") && published == 6;
}
int gaokun_himax_open_native_pins(void) { pins++; return !CASE("pins"); }
static himax_dev_t panel;
static unsigned resets, releases, reads, selector, address, select_reads, panel_test;
static void panel_reset(void *ctx,bool low) {
    (void)ctx;
    if (low) { assert(!resets++); selector = 0; }
    else { assert(resets && !releases++); }
}
static void panel_delay(void *ctx,unsigned us) { (void)ctx; now += us; }
himax_dev_t *gaokun_himax_dev(void) { return &panel; }
void gaokun_himax_set_xfer(int (*xfer)(void *,const uint8_t *,uint8_t *,size_t),void *ctx) {
    assert(panel_test && !mapped);
    panel.bus = (himax_bus_t){ xfer,ctx };
    panel.reset = panel_reset;
    panel.delay_us = panel_delay;
}
int lab_guard_check(void) {
    if (panel_test) return CASE("panel-blocked");
    if (burst) return CASE("burst-owner") || (++guards == 6 && CASE("burst-guard"));
    assert(fifo == 1);
    return CASE("busy");
}
static int panel_transfer(const uint8_t *tx,uint8_t *rx,size_t len) {
    assert(!mapped && !binding && !commanded);
    if (tx[0] == HIMAX_SPI_FUNCTION_WRITE) {
        assert(!rx);
        if (tx[1] == HIMAX_AHB_ADDR_BYTE_0) {
            assert(len == 6 || len == 10);
            memcpy(&address,tx+2,4);
            if (len == 10) {
                assert(address == HIMAX_DSRAM_SORTING_MODE_EN || address == HIMAX_DSRAM_SET_NFRAME ||
                       address == HIMAX_DSRAM_2ND_FLASH_RELOAD || address == HIMAX_REG_FW_CTRL ||
                       address == HIMAX_DSRAM_RAW_OUT_SEL);
                if (address == HIMAX_DSRAM_RAW_OUT_SEL) memcpy(&selector,tx+6,4);
            }
        }
        return 0;
    }
    assert(tx[0] == HIMAX_SPI_FUNCTION_READ);
    memset(rx,0,len);
    uint8_t *p = rx + HIMAX_BUS_R_HLEN;
    switch (tx[1]) {
    case HIMAX_AHB_ADDR_CONTI: *p = HIMAX_AHB_CMD_CONTI; break;
    case HIMAX_AHB_ADDR_INCR4: *p = HIMAX_AHB_CMD_INCR4; break;
    case HIMAX_AHB_ADDR_RDATA_BYTE_0: {
        unsigned value = 0;
        if (address == HIMAX_DSRAM_RAW_OUT_SEL) {
            if (++select_reads == 2 && CASE("panel-sel")) selector = 0;
            value = selector;
        }
        if (address == HIMAX_DSRAM_2ND_FLASH_RELOAD) value = HIMAX_DSRAM_FW_RELOAD_DONE;
        if (address == HIMAX_REG_FW_STATUS)
            value = CASE("panel-safe") ? HIMAX_FW_STATE_SAFE_MODE : HIMAX_FW_STATE_RUNNING;
        assert(len == HIMAX_BUS_R_HLEN + 4);
        memcpy(p,&value,4);
        break;
    }
    case HIMAX_AHB_ADDR_EVENT_STACK:
        assert(len == 5063 && releases == 1 && selector == HIMAX_RAW_OUT_SELECT);
        reads++;
        if (CASE("panel-bus")) return -1;
        if (CASE("panel-zero")) break;
        p[0]=0x5a; p[1]=0xa5;
        for (unsigned i=0;i<HIMAX_PIXELS;i++) p[5+i*2]=0x80;
        if (CASE("panel-torn") || reads == 1) p[HIMAX_REPORT_BYTES-1] ^= 1;
        break;
    default: assert(0);
    }
    return 0;
}
int q8b_spi_open(q8b_spi_t *s,unsigned bus,unsigned hz,unsigned mode) {
    assert(s == &engine && bus == 60 && hz == 9600000 && mode == 3);
    assert(pins == 1 && !CASE("pins"));
    s->stage = "ready";
    s->ready = true;
    s->speed_hz = hz;
    s->se = s->se_pa = BASE;
    REG(SE_DMA_IF)=1;
    return 0;
}
int q8b_spi_transfer(q8b_spi_t *s,const void *tx,void *rx,size_t len) {
    if (panel_test) return panel_transfer(tx,rx,len);
    assert(tx == rx && len == 5063);
    if (!s->dma.enabled) {
        assert(!mapped && !fifo && pins);
        fifo++;
        uint8_t *p = (uint8_t*)rx;
        assert(p[0] == HIMAX_SPI_FUNCTION_READ && p[1] == HIMAX_AHB_ADDR_EVENT_STACK);
        memset(p,0,len);
        p += HIMAX_BUS_R_HLEN;
        p[0]=0x5a; p[1]=0xa5;
        p[2]=1; p[4]=255; p[5]=CASE("fifo-bad") ? 254 : 255;
        if (burst) good_payload(p);
        s->sent = len;
        s->received = len - CASE("fifo-short");
        return CASE("fifo-error") ? -1 : 0;
    }
    assert(mapped == 1 && fifo == 1);
    return q8b_dma_transfer(s,tx,rx,len);
}
int q8b_smmu_map(uintptr_t *v,uint32_t *bus) {
    if (CASE("burst-route")) return -1;
    mapped++;
    *v = (uintptr_t)pool;
    *bus = 0x40000000;
    return 0;
}
int q8b_smmu_valid(void) {
    assert(mapped == 1 && !detached);
    return !(CASE("burst-lost") && commanded == 8);
}
int q8b_smmu_status(char *buf,unsigned size) { return snprintf(buf,size,"simulated"); }
int q8b_smmu_unmap(void) {
    assert(!binding && !REG(SE_TOP) && !REG(SE_DMA));
    detached++;
    return CASE("burst-detach") ? -2 : 0;
}
static uint32_t hw_rd(uintptr_t base,unsigned off) {
    assert(base == BASE && off < sizeof(regs));
    return REG(off);
}
static void hw_wr(uintptr_t base,unsigned off,uint32_t value) {
    assert(base == BASE && off < sizeof(regs));
    if (off == SE_TOP && value) {
        assert(use_irq && binding && commanded);
        activated++;
    }
    if (off == SE_COMMAND) {
        assert(value == 3U<<27 && (burst || !commanded));
        if (burst) assert(now >= previous_completion + 10000);
        assert(!REG(SE_TOP) && !REG(TX_CH+CH_IRQ) && !REG(RX_CH+CH_IRQ));
        commanded++;
    }
    if (off == CH_LEN + TX_CH) {
        assert(commanded && REG(CH_LEN + RX_CH) == value && value == 5063);
        assert(REG(TX_CH)==0x40000000 && REG(RX_CH)==0x40002000);
        assert(pool[0] == HIMAX_SPI_FUNCTION_READ && pool[1] == HIMAX_AHB_ADDR_EVENT_STACK);
    }
    if (off == SE_ACK) REG(SE_IRQ) &= ~value;
    if (off == TX_CH + CH_ACK || off == RX_CH + CH_ACK) REG(off-4) &= ~value;
    REG(off)=value;
}
static int sys_interrupt_setup(uint32_t irq, interrupt_handler_t *h) {
    assert(irq == 639 && use_irq && !REG(SE_TOP));
    if (h && (CASE("bind") || CASE("burst-bind"))) return -1;
    if (h) { assert(!binding); ++binds; }
    if (h && CASE("burst-spurious")) h->handler(639,h->data);
    if (!h) unbound++;
    if (!h && (CASE("unbind") || CASE("burst-unbind"))) return -1;
    binding=h;
    return 0;
}
static void complete(void) {
    assert(commanded);
    previous_completion = now;
    REG(TX_CH + CH_IRQ)=REG(RX_CH + CH_IRQ)=1;
    REG(TX_CH + CH_COUNT)=REG(RX_CH + CH_COUNT)=5063;
    uint8_t *p=pool + 8192 + HIMAX_BUS_R_HLEN;
    p[0]=0x5a; p[1]=0xa5;
    p[2]=1; p[4]=255; p[5]=CASE("checksum") ? 254 : 255;
    if (burst) good_payload(p);
    if (CASE("burst-crc") && commanded == 13) p[9] ^= 1;
}
static void proc_block_timeout(uintptr_t token,uint32_t us) {
    assert(binding && token == 0 && us);
    if (CASE("timeout") || CASE("burst-timeout")) { now += us; return; }
    /* Stages 4..7 consumed 66 commands. Stage 8 report 114 has valid
     * data and DONE on both channels but no delivery to the ISR. */
    if (CASE("burst-missing-irq") && commanded == 66 + 114) {
        assert(published == 113 && !interrupts && REG(SE_TOP));
        now += us;
        complete();
        return;
    }
    if (CASE("burst-storm")) {
        ++now;
        binding->handler(639,binding->data);
        return;
    }
    now += 4500;
    complete();
    binding->handler(639,binding->data);
}
static void proc_wakeup_by(int pid,uintptr_t token) {
    assert(pid == 23 && token == (uintptr_t)&engine.dma.done);
    wakes++;
}
static void usleep(unsigned us) {
    if (burst && us >= 1000) {
        assert(!REG(SE_TOP));
        /* An early wake must not shorten the report interval. */
        now += us == 10000 ? 9900 : us;
        return;
    }
    assert(!use_irq && !binding && us && !REG(SE_TOP));
    now += us;
    /* Poll iterations must never count toward the hardware storm limit. */
    if (!CASE("poll-timeout") && (!burst || sleeps >= 9)) complete();
}
int main(int argc,char **argv) {
    assert(argc==2);
    scenario=argv[1];
    burst = !strncmp(scenario,"burst",5);
    if (burst) {
        const unsigned count[] = {0,0,0,0,1,33,34,66,1066};
        unsigned level = scenario[5]=='-' ? 8 : (unsigned)(scenario[5]-'0');
        int result = lab_burst(level);
        if (!level || level > 8 || CASE("burst-owner")) {
            assert(result && !pins && !mapped && !binding);
        } else if (scenario[5]!='-') {
            assert(!result && fifo == 1 && commanded == count[level]);
            assert(!binding && mapped == (level>=2) && detached == mapped);
            assert(binds == (unsigned)(level>=3)+(level>=6) && unbound == binds);
            assert(activated == (level>=6 ? commanded-33 : 0) && wakes == activated);
            assert(published == (level==8 ? 1000U : 0));
            assert(!REG(SE_TOP) && !REG(SE_DMA));
            assert(lab_burst(level) == 2);
        } else {
            assert(result && fifo == 1 && !REG(SE_TOP));
            if (CASE("burst-route")) assert(!mapped && !commanded);
            else if (CASE("burst-bind") || CASE("burst-spurious"))
                assert(!commanded && !binding && detached);
            else if (CASE("burst-unbind")) assert(binding && unbound==1 && !commanded && !detached);
            else if (CASE("burst-guard")) assert(commanded==33 && !binding && detached);
            else if (CASE("burst-timeout") || CASE("burst-storm"))
                assert(commanded==34 && !binding && engine.dma.faulted && !detached);
            else if (CASE("burst-missing-irq")) {
                assert(commanded == 66+114 && engine.dma.completed == commanded);
                assert(!interrupts && wakes+1 == activated && engine.dma.late == 1);
                assert(!engine.dma.faulted && !engine.dma.timeouts && !engine.dma.errors);
                assert(engine.sent == 5063 && engine.received == 5063 && burst_payload_ok());
                assert(published == 113 && binds == 2 && unbound == binds && !binding);
                assert(mapped == 1 && detached == 1 && !REG(SE_DMA));
            }
            else if (CASE("burst-lost")) assert(commanded==8 && !detached);
            else if (CASE("burst-crc")) assert(commanded==13 && detached && !binding);
            else if (CASE("burst-publish")) assert(commanded==72 && published==6 && detached && !binding);
            else assert(CASE("burst-detach") && detached && !binding && commanded==1066);
        }
        printf("Lab simulated %s passed\n",scenario);
        return 0;
    }
    panel_test = !strncmp(scenario,"panel-",6);
    if (panel_test) {
        int result = lab_spi(LAB_PANEL_INIT);
        assert(!mapped && !binding && !commanded && !activated && !detached);
        assert(resets == (unsigned)!CASE("panel-blocked") && releases == resets);
        if (CASE("panel-ok") || CASE("panel-sel")) assert(!result && reads == 2);
        else if (CASE("panel-bus")) assert(result && reads == HIMAX_BUS_RETRY);
        else if (CASE("panel-safe") || CASE("panel-blocked")) assert(result && !reads);
        else assert(result && reads == 6);
        printf("Lab simulated %s passed\n",scenario);
        return 0;
    }
    int irq=strncmp(scenario,"poll",4)!=0;
    int rc=lab_spi(CASE("fifo") ? LAB_FIFO : irq);
    assert(pins == 1 && fifo == (unsigned)!CASE("pins"));
    if (CASE("pins") || !strncmp(scenario,"fifo",4) || CASE("busy")) {
        assert((rc == 0) == CASE("fifo"));
        assert(!mapped && !binding && !commanded && !activated && !detached);
        printf("Lab simulated preflight %s passed\n",scenario);
        return 0;
    }
    if (CASE("unbind")) {
        assert(rc && unbound && !detached && !REG(SE_TOP));
        return 0;
    }
    int timeout=CASE("timeout") || CASE("poll-timeout");
    assert((rc != 0) == (timeout || CASE("bind") || CASE("checksum")));
    assert(commanded == (unsigned)!CASE("bind"));
    assert(activated == (unsigned)(irq && commanded) && activated == unbound);
    assert(wakes == (unsigned)(irq && commanded && !timeout));
    assert(!binding && !REG(SE_TOP) && detached == (unsigned)!timeout);
    assert(engine.dma.faulted == timeout);
    printf("Lab simulated SPI %s passed\n",scenario);
    return 0;
}
