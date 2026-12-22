/* Host fixture. One process with two threads plus unrelated work. */
#include <assert.h>
#include <stdint.h>
#include <string.h>
enum { TASK_TYPE_PROC, TASK_TYPE_THREAD, SYS_GET_PROCS, SYS_GET_PROCS_NUM };
typedef struct { int pid, type; unsigned uuid, run_usec; char cmd[64]; } procinfo_t;
static procinfo_t table[] = {
    {22,TASK_TYPE_THREAD,1,7100,"driver_worker"},
    {20,TASK_TYPE_PROC,2,3800,"driver"},
    {21,TASK_TYPE_THREAD,3,2000,"input"},
    {23,TASK_TYPE_THREAD,4,150000,"other"},
    {24,TASK_TYPE_PROC,5,500000,"other"}
};
static int truncated;
static int syscall0(int op) { assert(op == SYS_GET_PROCS_NUM); return 5; }
static int syscall2(int op, int cap, uintptr_t p) {
    assert(op == SYS_GET_PROCS && cap >= 5);
    memcpy((void *)p,table,sizeof(table));
    return truncated ? cap : 5;
}
static int proc_getpid(int pid) { return pid == 23 ? 24 : 20; }
static uint64_t now;
static uint64_t hw_time(void) { return now; }
static void usleep(unsigned usec) { now += usec; }
static int getuid(void) { return 0; }
#define TOUCHCPU_HOST_TEST
#define main sample
#include "touchcpu.c"
#undef main
int main(void) {
    unsigned uuid = 0, tasks, rate;
    assert(!snapshot(20,&uuid,&tasks,&rate));
    assert(uuid == 2 && tasks == 3 && rate == 12900);
    table[1].uuid++;
    assert(snapshot(20,&uuid,&tasks,&rate));
    assert(snapshot(22,&uuid,&tasks,&rate));
    table[1].uuid--;
    truncated = 1;
    assert(snapshot(20,&uuid,&tasks,&rate));
    truncated = 0;
    char *args[] = { "touchcpu", "20", "3", NULL };
    assert(!sample(3,args) && now >= 3000000);
    return 0;
}
