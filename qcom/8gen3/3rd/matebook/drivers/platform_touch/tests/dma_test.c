/* Fake one GENI serial engine and dispatch through the actual registered ISR.
 * Start a fresh process for each fault since a quarantined engine cannot reopen. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define GAOKUN_TOUCH_HW_H
#define Q8B_PLATFORM_TEST
#define slog(...) ((void)0)
typedef uintptr_t ewokos_addr_t;
typedef struct { void (*handler)(uint32_t, uintptr_t); uintptr_t data; } interrupt_handler_t;
static uint64_t now;
static uint64_t hw_time(void) { return now; }
static void hw_delay(unsigned us) { (void)us; assert(!"busy delay during DMA"); }
static unsigned hw_page_size(void) { return 4096; }
static uintptr_t hw_device_map(uintptr_t va, uintptr_t pa, unsigned size) {
    assert(va == 0x5b120000U && pa == 0x15000000U && size == 65536);
    return va;
}
static uint32_t hw_rd(uintptr_t, unsigned);
static void hw_wr(uintptr_t, unsigned, uint32_t);
static uintptr_t dma_alloc(uint32_t);
static uintptr_t dma_phy_addr(uintptr_t);
static void dma_free(uintptr_t);
static int sys_interrupt_setup(uint32_t, interrupt_handler_t *);
static void proc_block_timeout(uintptr_t, uint32_t);
static void proc_wakeup_by(int, uintptr_t);
#define getpid() 23
#include "../q8b_spi.c"
#include "../q8b_dma.c"
#include "../q8b_platform.c"

#define PA 0x81000000U
#define REG(off) regs[(off) / 4]
static uint8_t pool[16384] __attribute__((aligned(4096)));
static uint32_t regs[4096 / 4];
static interrupt_handler_t isr;
static q8b_spi_t test_spi;
static unsigned requests, allocs, blocks, wakes, reads, arms, commands;
static unsigned resets, masks, aborts;
static const char *scenario;
#define CASE(s) (!strcmp(scenario, s))

/* Distinct address spaces catch any accidental CPU PA in a descriptor. */
#define TEST_IOVA 0x41000000U
static unsigned maps, unmaps;
int q8b_smmu_map(uintptr_t *va, uint32_t *addr) {
    assert(maps == unmaps && !requests);
    maps++;
    if (CASE("iova-reject")) return -1;
    if (CASE("iova-poison")) return -2;
    *va = (uintptr_t)pool;
    *addr = TEST_IOVA;
    return 0;
}
int q8b_smmu_valid(void) {
    return maps == unmaps + 1 && !(CASE("iova-lost") && commands);
}
int q8b_smmu_unmap(void) {
    assert(maps == unmaps + 1 && !isr.handler && !REG(IRQ_EN) && !REG(DMA_MODE));
    unmaps++;
    return CASE("iova-rollback") ? -1 : 0;
}
static uintptr_t dma_alloc(uint32_t n) {
    requests++;
    assert(n <= sizeof(pool) && !allocs);
    if (CASE("oom")) return 0;
    allocs++;
    return (uintptr_t)pool;
}
static uintptr_t dma_phy_addr(uintptr_t p) {
    uintptr_t offset = p - (uintptr_t)pool;
    assert(allocs && offset < sizeof(pool));
    if (CASE("high")) return UINT64_C(0x100000000) + offset;
    if (CASE("gap") && offset >= 4096) return PA + offset + 4096;
    return PA + offset;
}
static void dma_free(uintptr_t p) {
    assert(p == (uintptr_t)pool && allocs);
    allocs--;
}
static int sys_interrupt_setup(uint32_t irq, interrupt_handler_t *handler) {
    assert(irq == 639 && !REG(IRQ_EN));
    if (!handler) {
        assert(isr.handler);
        if (CASE("pinned") || CASE("iova-unbind")) return -1;
        memset(&isr, 0, sizeof(isr));
        return 0;
    }
    assert(handler->handler);
    if (CASE("noirq") || CASE("iova-noirq") || CASE("iova-rollback")) return -1;
    isr = *handler;
    return 0;
}
static void interrupt(unsigned tx, unsigned rx, unsigned cmd) {
    REG(0xc40) |= tx;
    REG(0xd40) |= rx;
    REG(M_IRQ) |= cmd;
    isr.handler(639, isr.data);
}
static void proc_block_timeout(uintptr_t token, uint32_t us) {
    assert(token == 0 && us > 0 && ++blocks < 100);
    if (CASE("iova-ok") && test_spi.dma.completed == 100) {
        REG(0xc40) = REG(0xd40) = REG(M_IRQ) = 1;
        now += us;
        return;
    }
    if (CASE("iova-ok") && test_spi.dma.completed == 101) {
        REG(STATUS) = ACTIVE;
        interrupt(1,1,1);
        REG(STATUS) = 0;
        now += us;
        return;
    }
    if (CASE("iova-storm")) { interrupt(0, 0, 0); return; }
    if (CASE("timeout")) { now += us; return; }
    if (CASE("bus")) { interrupt(0, 4, 0); return; }
    if (CASE("command")) { interrupt(0, 0, 2); return; }
    if (CASE("txfirst")) {
        assert(blocks <= 2);
        if (blocks == 1) {
            interrupt(1, 0, 0);
            assert(!wakes);
        } else interrupt(0, 1, 1);
        return;
    }
    if (CASE("active")) {
        assert(blocks <= 2);
        if (blocks == 1) {
            REG(STATUS) = ACTIVE;
            interrupt(1, 1, 0);
            assert(!wakes);
        } else {
            REG(STATUS) = 0;
            interrupt(0, 0, 1);
        }
        return;
    }
    if (CASE("split")) {
        if (blocks == 1) interrupt(0, 0, 0);
        if (blocks == 2) interrupt(0, 0, 1);
        if (blocks == 3) interrupt(0, 1, 0);
        if (blocks == 4) interrupt(1, 0, 0);
        assert(wakes == (blocks == 4));
        return;
    }
    interrupt(1, 1, 1);
}
static void proc_wakeup_by(int pid, uintptr_t token) {
    assert(pid == 23 && token == (uintptr_t)&test_spi.dma.done);
    wakes++;
}
static uint32_t hw_rd(uintptr_t base, unsigned off) {
    if (base == 0x5b120000U) {
        switch (off) {
        case 0x00:
            if (CASE("smmu-disabled")) return 1;
            if (CASE("smmu-extended")) return 1U << 3;
            if (CASE("smmu-unmatched")) return 1U << 10;
            return 0;
        case 0x20: return (1U << 27) | (12U << 9) | 2U;
        case 0x800:
            if (CASE("smmu-translated") || CASE("smmu-duplicate") || CASE("combined"))
                return 0x80000563U;
            return 0;
        case 0x804: return CASE("smmu-duplicate") ? 0x80000563U : 0U;
        case 0xc00: case 0xc04: return CASE("smmu-translated") ? 0U : 1U << 16;
        default: return 0;
        }
    }
    assert(base == SE_VA && off < sizeof(regs) && ++reads < 128);
    if (off == RX_FIFO) {
        assert(!(REG(DMA_MODE) & 1U) && !REG(IRQ_EN));
        REG(RX_STATUS) = 0;
        return REG(TX_FIFO);
    }
    return REG(off);
}
static void hw_wr(uintptr_t base, unsigned off, uint32_t v) {
    assert(base == SE_VA && off < sizeof(regs));
    if (off == DMA_MODE && CASE("iova-stuck") && !(v & 1)) return;
    if (off == M_CMD && !(REG(DMA_MODE) & 1)) {
        assert(!REG(IRQ_EN) && REG(M_IRQ_EN) == 0x321);
        REG(M_IRQ) = CMD_DONE;
        /* Delayed GIC delivery must not clear a FIFO completion. */
        if (isr.handler) interrupt(0, 0, 0);
        assert(REG(M_IRQ) == CMD_DONE);
        return;
    }
    if (off == TX_FIFO) {
        assert(!(REG(DMA_MODE) & 1) && REG(TX_LEN) <= 4);
        if (REG(RX_LEN)) REG(RX_STATUS) = (1U<<31) | (REG(RX_LEN)<<28) | 1;
    }
    REG(off) = v;
    switch (off) {
    case M_CLEAR: REG(M_IRQ) &= ~v; break;
    case DMA_TX_CLEAR: REG(0xc40) &= ~v; break;
    case DMA_RX_CLEAR: REG(0xd40) &= ~v; break;
    case 0xd3c: assert(commands == 1 && !arms); arms = 1; break;
    case 0xc3c: assert(arms == 1); arms = 2; break;
    case M_CMD: assert(!arms && v >> 27 == 3); commands++; break;
    case IRQ_EN: if (!v && commands) masks++; break;
    case M_CTRL: if (v & 2) aborts++; break;
    case 0xc58: case 0xd58: assert(masks); resets++; break;
    }
    if (arms == 2 && commands) {
        unsigned n = REG(0xd3c);
        assert(REG(0xc3c) == n && REG(TX_LEN) == n && REG(RX_LEN) == n);
        unsigned base_addr = maps ? TEST_IOVA : PA;
        unsigned stride = maps ? 8192U : Q8B_SPI_MAX_XFER;
        assert(REG(0xc30) == base_addr && REG(0xd30) == base_addr + stride);
        assert(!REG(0xc34) && !REG(0xd34) && n <= Q8B_SPI_MAX_XFER);
        arms = 3;
        for (unsigned i = 0; i < n; i++) {
            assert(pool[i] == (maps && i < 2 ? (i ? 0x30 : 0xf3) :
                    CASE("rxonly") ? 0xff : (uint8_t)i));
            pool[stride + i] = pool[i] ^ 0x5a;
        }
        REG(0xc54) = n;
        REG(0xd54) = n - CASE("short");
    }
    if (off == IRQ_EN && v && commands && CASE("early")) interrupt(1, 1, 1);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    scenario = argv[1];
    test_spi.ready = true;
    test_spi.se = SE_VA;
    test_spi.se_pa = 0x998000;
    test_spi.speed_hz = 9600000;
    REG(0xe20) = !(CASE("unsupported") || CASE("pinned") || CASE("iova-unsupported"));
    REG(IRQ_EN) = 15;
    REG(M_IRQ_EN) = 0x321;
    test_spi.fifo_depth = test_spi.rx_depth = 16;
    int translated = !strncmp(scenario, "iova-", 5);
    int result = translated ? q8b_platform_enable_smmu(&test_spi) : q8b_platform_enable(&test_spi);
    if (translated) assert(!requests);
    if (CASE("iova-reject") || CASE("iova-unsupported") || CASE("iova-noirq")) {
        assert(result < 0 && !test_spi.dma.enabled && test_spi.ready);
        assert(!isr.handler && !commands && REG(IRQ_EN) == 15);
        assert(unmaps == (unsigned)CASE("iova-noirq"));
        assert(maps == (unsigned)!CASE("iova-unsupported"));
    } else if (CASE("iova-poison")) {
        assert(result == -8 && test_spi.dma.faulted && !test_spi.ready);
        assert(!unmaps && !commands && !isr.handler);
    } else if (CASE("iova-rollback")) {
        assert(result == -8 && test_spi.dma.faulted && !test_spi.ready);
        assert(unmaps && !commands);
    } else if (!strncmp(scenario, "smmu-", 5)) {
        assert(result == -7 && !requests && !commands && !isr.handler);
        assert(REG(IRQ_EN) == 15 && test_spi.ready);
    } else if (CASE("pinned")) {
        assert(result == -6 && test_spi.dma.faulted && !test_spi.ready);
        assert(!commands && !REG(IRQ_EN) && allocs);
    } else if (CASE("oom") || CASE("gap") || CASE("high") || CASE("noirq") ||
               CASE("unsupported")) {
        assert(!isr.handler);
        assert(result < 0 && !test_spi.dma.enabled && test_spi.ready);
        assert(!allocs && !commands && REG(IRQ_EN) == 15);
    } else if (translated) {
        assert(!result && test_spi.dma.enabled && isr.handler);
        uint8_t frame[5063], short_tx[3] = {0xf3, 0x30, 0}, short_rx[3];
        for (unsigned j = 0; j < (CASE("iova-ok") ? 256U : 1U); j++) {
            reads = blocks = wakes = commands = arms = 0;
            for (unsigned i=0; i<sizeof(frame); i++) frame[i] = (uint8_t)i;
            frame[0] = 0xf3; frame[1] = 0x30;
            result = q8b_spi_transfer(&test_spi,frame,frame,sizeof(frame));
            assert(!REG(IRQ_EN) && commands == 1 && arms == 3);
            if (CASE("iova-lost") || CASE("iova-storm")) {
                assert(result && test_spi.dma.faulted && !test_spi.ready);
                if (CASE("iova-storm")) assert(blocks == 9 && test_spi.dma.storms == 1);
                assert(q8b_platform_disable_smmu(&test_spi) == -2 && !unmaps);
                assert(frame[0] == 0xf3 && !test_spi.dma.completed);
                printf("Gaokun3 GENI DMA %s passed\n", scenario);
                return 0;
            }
            assert(!result && test_spi.dma.completed == j+1 && blocks == 1 && wakes == (j != 100 && j != 101));
            assert(test_spi.dma.late == (unsigned)(j >= 100) + (j >= 101));
            assert(frame[0] == (0xf3 ^ 0x5a) && frame[5062] == ((uint8_t)5062 ^ 0x5a));
            if (!CASE("iova-ok") || (j % 4)) continue;
            assert(!q8b_spi_transfer(&test_spi,short_tx,short_rx,3));
            assert(!memcmp(short_tx,short_rx,3));
            assert(!q8b_spi_transfer(&test_spi,short_tx,NULL,3));
            assert(!REG(DMA_MODE) && !REG(IRQ_EN) && commands == 1);
        }
        reads = 0;
        if (CASE("iova-busy")) REG(SE_DEBUG) = 1;
        if (CASE("iova-drift")) REG(DMA_MODE) = 0;
        result = q8b_platform_disable_smmu(&test_spi);
        if (CASE("iova-ok")) {
            assert(!result && unmaps == 1 && !isr.handler && test_spi.ready);
            assert(!test_spi.dma.enabled && !test_spi.dma.tx && !test_spi.dma.rx);
            assert(!q8b_spi_transfer(&test_spi,short_tx,short_rx,3));
            assert(!q8b_platform_enable_smmu(&test_spi) && maps == 2);
            assert(!q8b_platform_disable_smmu(&test_spi) && unmaps == 2);
        } else {
            assert(result == -2 && test_spi.dma.faulted && !test_spi.ready && !unmaps);
        }
    } else {
        assert(!result && test_spi.dma.enabled && isr.handler);
        uint8_t frame[Q8B_SPI_MAX_XFER + 1];
        assert(q8b_spi_transfer(&test_spi, frame, frame, sizeof(frame)) < 0);
        const size_t sizes[] = {5063, 3, Q8B_SPI_MAX_XFER};
        for (unsigned j = 0; j < sizeof(sizes)/sizeof(sizes[0]); j++) {
            size_t n = sizes[j];
            for (size_t i = 0; i <= n; i++) frame[i] = (uint8_t)i;
            reads = blocks = wakes = commands = arms = 0;
            result = q8b_spi_transfer(&test_spi, CASE("rxonly") ? NULL : frame,
                                      CASE("txonly") ? NULL : frame, n);
            assert(!REG(IRQ_EN));
            assert(commands == 1 && arms == 3 && frame[n] == (uint8_t)n);
            if (CASE("split") || CASE("early") || CASE("active") || CASE("combined") ||
                CASE("txfirst") || CASE("txonly") || CASE("rxonly")) {
                assert(!result && test_spi.dma.completed == j + 1 && !unmaps);
                unsigned expected = CASE("early") ? 0U : CASE("split") ? 4U :
                                    (CASE("active") || CASE("txfirst")) ? 2U : 1U;
                assert(blocks == expected);
                assert(test_spi.sent == n && test_spi.received == (CASE("txonly") ? 0 : n));
                for (size_t i = 0; i < n; i++) {
                    uint8_t input = CASE("rxonly") ? 0xff : (uint8_t)i;
                    assert(frame[i] == (CASE("txonly") ? input : input ^ 0x5a));
                }
            } else {
                assert(result < 0 && test_spi.dma.faulted && !test_spi.ready);
                assert(!REG(IRQ_EN) && resets == 2 && aborts && allocs);
                if (CASE("timeout")) assert(now && now <= 50000 && test_spi.dma.timeouts);
                for (size_t i = 0; i < n; i++) assert(frame[i] == (uint8_t)i);
                /* A late completion after quarantine cannot wake a waiter,
                 * free storage, publish data or authorize a new command. */
                unsigned prior_wakes = wakes;
                interrupt(1, 1, 1);
                assert(wakes == prior_wakes && !test_spi.dma.completed && allocs == 1);
                assert(q8b_spi_transfer(&test_spi, frame, frame, n) < 0 && commands == 1);
                break;
            }
        }
    }
    printf("Gaokun3 GENI DMA %s passed\n", scenario);
    return 0;
}
