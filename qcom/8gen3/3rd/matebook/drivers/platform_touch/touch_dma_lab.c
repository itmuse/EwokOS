/* This executable is never part of boot. Hardware ownership operations
 * are absent from the live diagnostic, including its link dependencies. */
#include <stdio.h>
#include <string.h>
#include "q8b_smmu.h"
#include "lab_ops.h"
#ifdef Q8B_LAB_OFFLINE
#include "lab_trace.h"
#endif

int main(int argc, char **argv) {
    if (argc == 2) {
        if (!strcmp(argv[1], "guard-only")) {
            int refused = lab_guard_check();
            puts(refused ? "guard-only REFUSED" : "guard-only clear (no hardware accessed)");
            return refused ? 2 : 0;
        }
        if (!strcmp(argv[1], "snapshot")) return q8b_lab_snapshot();
        if (!strcmp(argv[1], "tables")) return q8b_lab_tables();
        if (!strcmp(argv[1], "se")) return lab_se();
        if (!strcmp(argv[1], "soft-scoped")) return lab_scoped();
        if (!strcmp(argv[1], "soft10")) return lab_soft10();
        if (!strcmp(argv[1], "soft")) return lab_soft();
    }
#ifdef Q8B_LAB_OFFLINE
    if (argc == 3 && !strcmp(argv[2], "--exclusive")) {
        const char *names[] = {"cb","s2cr","route","dma","irq","fifo","panel-init"};
        /* Each invocation owns the hardware. No hidden panel reset or
         * fallback to a lower stage after an error. */
        int share = !strcmp(argv[1],"sample");
        if (share || (!strncmp(argv[1],"burst",5) && argv[1][5] >= '1' &&
                      argv[1][5] <= '8' && !argv[1][6])) {
            if (lab_guard_check()) return 2;
            unsigned stage = share ? 8U : (unsigned)(argv[1][5] - '0');
            LAB_TRACE("exclusive stage=%s begin",argv[1]);
            int rc = stage == 8 ? lab_sample(share) : lab_burst(stage);
            LAB_TRACE("exclusive stage=%s end rc=%d",argv[1],rc);
            return rc;
        }
        for (unsigned i = 0; i < sizeof(names)/sizeof(*names); i++) {
            if (strcmp(argv[1], names[i])) continue;
            if (lab_guard_check()) {
                puts("REFUSED: boot a dedicated offline image without desktop or touch owners");
                return 2;
            }
            LAB_TRACE("exclusive stage=%s begin", names[i]);
            int rc = i < 3 ? q8b_lab_route(i+1) : lab_spi(i-3);
            LAB_TRACE("exclusive stage=%s end rc=%d", names[i], rc);
            return rc;
        }
    }
    puts("offline only: cb|s2cr|route|panel-init|fifo|dma|irq|burst1..burst8|sample --exclusive");
#endif
    puts("live diagnostics: guard-only|snapshot|tables|se|soft|soft-scoped|soft10");
    return 2;
}
