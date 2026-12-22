/* Dedicated maintenance boot only. No live takeover, even if the driver
 * happens to be between reports or still starting up. Process snapshots
 * don't arbitrate races: this image must not launch other SE6 owners. */
#include "lab_ops.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#ifndef Q8B_LAB_TEST
#include <dirent.h>
#include <unistd.h>
#include <ewoksys/proc.h>
#include <ewoksys/vdevice.h>
#include <ewoksys/syscall.h>
#endif

static const char *nodes_busy(int driver) {
    DIR *dir = opendir("/dev");
    if (!dir) return "dev-unavailable";
    struct dirent *entry;
    unsigned seen = 0;
    const char *busy = NULL;
    while ((entry = readdir(dir))) {
        const char *s = entry->d_name;
        if (!strcmp(s,"x")) busy = "desktop-node";
        else if (!strncmp(s,"bt",2)) busy = "bluetooth-node";
        else if (!strcmp(s,"touch") || (!driver && !strcmp(s,"touch0")))
            busy = "touch-node";
        if (busy) break;
        seen++;
    }
    if (closedir(dir) || (!seen && !busy)) return "dev-incomplete";
    /* A maintenance console may use /dev/disp0. The only touch node
     * allowed to coexist with this guard is the driver's own mount. */
    if (!busy && driver && dev_get_pid("/dev/touch0") != getpid()) return "touch-owner";
    return busy;
}

/* EwokOS sudo remains as a relay while sudod runs our executable. Only
 * exempt an actual sudo executable from lab-name matching in arguments.
 * The child still appears separately in the global process snapshot. */
static int sudo_relay(const char *cmd) {
    const char *end = strchr(cmd, ' ');
    if (!end) return 0;
    const char *name = end;
    while (name != cmd && name[-1] != '/') name--;
    return end-name == 4 && !strncmp(name,"sudo",4);
}

static const char *guard_reason(int driver) {
    if (getuid() != 0) return "root-required";
    const char *reason = nodes_busy(driver);
    if (reason) return reason;
    reason = "process-snapshot";
    int n = (int)syscall0(SYS_GET_PROCS_NUM);
    int self = getpid();
    if (n <= 0 || n > 65536 || self <= 0) return reason;
    procinfo_t *p = malloc(sizeof(*p) * (unsigned)n);
    if (!p) return reason;
    int own = 0;
    if ((int)syscall2(SYS_GET_PROCS,n,(uintptr_t)p) != n ||
        (int)syscall0(SYS_GET_PROCS_NUM) != n) goto fail;
    const char *bad[] = { "platform_touch", "touch2", "touch3", "touch4", "touch5", "himaxd",
        "/dev/touch0", "btd", "/dev/bt0", "xserverd" };
    for (int i = 0; i < n; i++) {
        if (p[i].pid == self) { own++; continue; }
        p[i].cmd[sizeof(p[i].cmd)-1] = 0;
        for (unsigned j = 0; j < sizeof(bad)/sizeof(*bad); j++)
            if (strstr(p[i].cmd,bad[j])) {
                /* A requesting devcmd or its sudo relay can still be alive.
                 * Other owners are checked independently, including mount PID. */
                if (driver && !strcmp(bad[j],"/dev/touch0") &&
                    strstr(p[i].cmd,"devcmd /dev/touch0 ")) continue;
                reason = bad[j];
                goto fail;
            }
        if (!sudo_relay(p[i].cmd) &&
            (strstr(p[i].cmd,"touch_dma_lab") || strstr(p[i].cmd,"lab_exclusive") ||
             strstr(p[i].cmd," --exclusive"))) {
            reason = "competing-lab";
            goto fail;
        }
    }
    free(p);
    return own == 1 ? nodes_busy(driver) : reason;
fail:
    free(p);
    return reason;
}

int lab_guard_check(void) {
    const char *reason = guard_reason(0);
    if (reason) printf("guard: %s\n",reason);
    return reason ? -1 : 0;
}

/* Called by the driver loop only, never by the IPC command handler.
 * Process snapshots cannot exclude a later X/BT launch. Require a
 * dedicated maintenance profile in addition to both runtime snapshots. */
const char *lab_driver_guard(void) {
    const char *mark = getenv("GK_TOUCH_MAINTENANCE");
    if (!mark || strcmp(mark,"1")) return "maintenance-required";
    return guard_reason(1);
}
