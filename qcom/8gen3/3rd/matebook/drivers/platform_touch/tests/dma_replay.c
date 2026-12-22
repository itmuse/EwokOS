/* AArch64 userspace replay with an in-memory GENI model. No real device
 * mapping, IPC DMA allocation, hardware IRQ or touch-service access. */
#undef NDEBUG
#define main run_dma_case
#include "dma_test.c"
#undef main

int main(void) {
    static const char *const cases[] = {
        "iova-ok", "combined", "split", "txfirst", "early", "active",
        "txonly", "rxonly", "short", "timeout", "bus", "command"
    };
    puts("SIMULATION ONLY: memory-backed GENI, injected interrupts");
    for (unsigned i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
        memset(&test_spi, 0, sizeof(test_spi));
        memset(&isr, 0, sizeof(isr));
        memset(&se6_handler, 0, sizeof(se6_handler));
        memset(regs, 0, sizeof(regs));
        memset(pool, 0, sizeof(pool));
        owner_pid = now = requests = allocs = blocks = wakes = reads = 0;
        arms = commands = resets = masks = aborts = maps = unmaps = 0;
        char *args[] = { "simulation", (char *)cases[i], NULL };
        if (run_dma_case(2, args)) return 1;
    }
    puts("SIMULATION ONLY: 12 replay scenarios PASS");
    return 0;
}
