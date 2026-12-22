/* Read-only process accounting, no I/O against the driver. Each get_procs()
 * refreshes normalized usec/s in the current kernel accounting window.
 * Stagger samples across 2s resets. These are estimates, not CPU deltas. */
#ifndef TOUCHCPU_HOST_TEST
#include "gaokun_hw.h"
#include <ewoksys/proc.h>
#endif
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

static int snapshot(int pid, unsigned *uuid, unsigned *tasks, unsigned *rate) {
    int cap = (int)syscall0(SYS_GET_PROCS_NUM) + 32;
    if (cap < 33 || cap > 65536) return -1;
    procinfo_t *p = malloc(sizeof(*p) * cap);
    if (!p) return -1;
    int n = (int)syscall2(SYS_GET_PROCS,cap,(uintptr_t)p);
    *tasks = *rate = 0;
    int valid = 0;
    if (n < cap) for (int i = 0; i < n; i++) {
        if (p[i].pid == pid && p[i].type == TASK_TYPE_PROC) {
            p[i].cmd[sizeof(p[i].cmd)-1] = 0;
            if (!*uuid) printf("pid=%d uuid=%u cmd=%s\n",pid,p[i].uuid,p[i].cmd);
            if (*uuid && *uuid != p[i].uuid) break;
            *uuid = p[i].uuid;
            valid = 1;
        } else if (p[i].type != TASK_TYPE_THREAD || proc_getpid(p[i].pid) != pid) continue;
        *rate += p[i].run_usec;
        (*tasks)++;
    }
    free(p);
    return valid && *uuid ? 0 : -1;
}

int main(int argc, char **argv) {
    int pid = argc == 3 ? atoi(argv[1]) : 0;
    int sec = argc == 3 ? atoi(argv[2]) : 0;
    if (getuid() || pid <= 0 || sec < 3 || sec > 300) {
        puts("usage: sudo touchcpu PID seconds(3-300)");
        return 2;
    }
    unsigned uuid = 0, count = 0, peak = 0, lo = ~0U, hi = 0;
    uint64_t start = hw_time(), total = 0, elapsed;
    do {
        unsigned tasks, rate;
        if (snapshot(pid,&uuid,&tasks,&rate)) {
            puts("incomplete snapshot or pid changed");
            return 1;
        }
        total += rate;
        if (tasks < lo) lo = tasks;
        if (tasks > hi) hi = tasks;
        if (rate > peak) peak = rate;
        count++;
        usleep(373000);
        elapsed = hw_time() - start;
        if (count > 5U * (unsigned)sec) return 1;
    } while (elapsed < (uint64_t)sec * 1000000U);
    unsigned avg = (unsigned)(total / count);
    printf("elapsed_ms=%u samples=%u tasks=%u-%u mean_usecs_per_sec=%u peak=%u CPU=%u.%02u%% of one core (sampled)\n",
           (unsigned)(elapsed/1000),count,lo,hi,avg,peak,avg/10000,(avg/100)%100);
    return 0;
}
