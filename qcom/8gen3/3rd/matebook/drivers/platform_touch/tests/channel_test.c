/* CPU-only host fixture. Exercise production atomics and edge translation;
 * kernel permissions and real scheduler behaviour still require board checks. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <pthread.h>
#include <string.h>
#include <sched.h>
#include "../frame_queue.h"
#define TOUCH_CHANNEL_TEST
enum { IPC_CREAT=01000, IPC_EXCL=02000, IPC_RMID=0, TASK_TYPE_PROC=0 };
typedef struct { int uid,gid,type; uint32_t uuid; } procinfo_t;
static void *mapping, *probe;
static uint32_t uuid=101;
static int who, group, writable, refs, exists, fail_map;
static int getuid(void) { return who; }
static int getgid(void) { return group; }
static int getpid(void) { return 45; }
static uint32_t proc_get_uuid(int pid) { return pid==45 ? uuid : 0; }
static int proc_check_uuid(int pid, uint32_t u) { return pid==45 && uuid==u; }
static int proc_info(int pid, procinfo_t *p) {
    if (pid!=45 || (p==probe && !writable)) return -1;
    *p=(procinfo_t){.uuid=uuid};
    return 0;
}
static uint64_t tick=100000;
static uint64_t hw_time(void) { return tick; }
static int shmget(int key, int size, int flags) {
    assert(key && size<=4096);
    if (!flags) return exists ? 9 : -1;
    assert(flags==(IPC_CREAT|IPC_EXCL|0640));
    if (exists) return -1;
    exists=1;
    return 9;
}
static void *shmat(int key, void *ptr, int flags) {
    assert(key==9 && exists && !ptr && !flags);
    if (fail_map) return (void *)-1;
    refs++;
    return mapping;
}
static void shmdt(void *p) {
    assert(p==mapping && refs>0);
    if (!--refs) exists=0;
}
static void shmctl(int key,int op,void *p) {
    assert(key==9 && !refs && exists && op==IPC_RMID && !p);
    exists=0;
}
#include "../touch_channel.c"
static ring_t memory;
static void connect_reader(void) {
    who=0;
    assert(!touch_channel_create() && touch_channel_id()==9);
    writer=NULL; /* switch to separate reader context */
    assert(touch_channel_attach(45,9)<0);
    who=1;
    group=1;
    assert(touch_channel_attach(45,9)<0);
    group=0;
    assert(touch_channel_attach(46,9)<0 && touch_channel_attach(45,8)<0);
    writable=1;
    assert(touch_channel_attach(45,9)<0 && refs==1);
    writable=0;
    assert(!touch_channel_attach(45,9) && refs==2);
    assert(touch_channel_attach(45,9)<0);
    writer=&memory; /* both contexts now active */
}

static touch_frame_s sample(uint32_t n) {
    return (touch_frame_s){.timestamp_ms=n,.count=1,
        .contacts={{n,2,n%2560,n%1600}}};
}
static void check_edges(void) {
    touch_frame_s f=sample(1), out;
    frame_queue_t q={0};
    touch_record_t r;
    assert(!touch_channel_next(&out,tick+35000000U));
    assert(!touch_channel_publish(&f));
    assert(touch_channel_next(&out,tick+70)==1 && !memcmp(&f,&out,sizeof(f)));
    assert(stats.latency_us==70 && stats.received==1);
    frame_push(&q,&out);
    assert(frame_pop(&q,&r) && frame_pop(&q,&r) && (r.state&0x700)==PRESS<<8);
    assert(touch_channel_next(&out,tick+STALE_US+71)==1 && out.flags==TOUCH_FRAME_CANCEL);
    frame_push(&q,&out);
    assert(frame_pop(&q,&r) && frame_pop(&q,&r) && (r.state&0x700)==CANCEL<<8);
    assert(!touch_channel_next(&out,tick+STALE_US+72) && stats.stalls==1 && stats.first_stall_seq==1);
    tick+=250000;
    assert(!touch_channel_publish(&f));
    STORE(&memory.slots[2].stamp,3);
    assert(!touch_channel_next(&out,tick) && stats.retries==1);
    STORE(&memory.slots[2].stamp,4);
    assert(touch_channel_next(&out,tick)==1 && out.count==1);
    for (unsigned i=0; i<RING+3; i++) assert(!touch_channel_publish(&f));
    assert(touch_channel_next(&out,tick)==1 && out.flags && stats.lost==RING+2);
    assert(touch_channel_next(&out,tick)==1 && out.count==1);
    assert(!touch_channel_publish(&f));
    assert(touch_channel_next(&out,tick+STALE_US+1)==1 && out.flags && stats.invalid==1);
    f.contacts[0].x=2560;
    assert(touch_channel_publish(&f)<0);
    assert(touch_channel_next(&out,tick)==1 && out.flags);
    assert(!touch_channel_publish(NULL));
    assert(touch_channel_next(&out,tick)==1 && out.flags);
    uuid++;
    assert(touch_channel_next(&out,tick)<0);
    uuid--;
    touch_channel_close();
    assert(touch_channel_next(&out,tick)<0 && refs==1 && touch_channel_id()==-1);
    touch_channel_detach();
    assert(!refs && !exists);
}
static void check_finite(unsigned n, int finish, int inject_gap) {
    connect_reader();
    touch_frame_s out;
    unsigned pending = 7;
    for (unsigned i=1; i<=n; ++i) {
        tick += 5000;
        touch_frame_s f=sample(i);
        assert(!touch_channel_publish(&f));
        if (i>n-pending) continue;
        assert(touch_channel_next(&out,tick)==TOUCH_FRAME && out.timestamp_ms==i);
        if (inject_gap && (i==321 || i==577)) {
            tick+=STALE_US+1;
            assert(touch_channel_next(&out,tick)==TOUCH_FRAME && out.flags==TOUCH_FRAME_CANCEL);
            assert(stats.first_stall_seq==321);
        }
    }
    if (finish) {
        touch_channel_finish();
        touch_channel_finish();
        assert(touch_channel_publish(NULL)<0);
    }
    for (unsigned i=n-pending+1; i<=n; i++)
        assert(touch_channel_next(&out,tick)==TOUCH_FRAME && out.timestamp_ms==i);
    assert(stats.sequence==n && stats.received==n);
    if (!finish) touch_channel_close();
    /* Long teardown must not turn a completed stream into a stall. */
    int rc=touch_channel_next(&out,tick+2000000U);
    assert(rc==(finish ? TOUCH_EOS : TOUCH_SOURCE_LOST));
    assert(stats.stalls==(inject_gap ? 2U : 0U));
    assert(touch_channel_complete(rc)==(finish && !inject_gap && n==1000));
    assert(!touch_channel_complete(TOUCH_IDLE));
    touch_channel_detach();
    touch_channel_close();
    assert(!exists && !refs);
}

#define N 50000
static void *produce(void *p) {
    (void)p;
    for (uint32_t i=1; i<=N; i++) {
        touch_frame_s f=sample(i);
        assert(!touch_channel_publish(&f));
        if (!(i%32)) sched_yield();
    }
    return NULL;
}
int main(void) {
    mapping=&memory;
    probe=&memory.readonly_probe;
    fail_map=1;
    assert(touch_channel_create()<0 && !exists);
    fail_map=0;
    exists=1;
    assert(touch_channel_create()<0);
    exists=0;
    connect_reader();
    check_edges();
    check_finite(1000,1,0);
    check_finite(1000,0,0);
    check_finite(999,1,0);
    check_finite(1001,1,0);
    check_finite(1000,1,1);
    connect_reader();
    pthread_t thread;
    assert(!pthread_create(&thread,NULL,produce,NULL));
    while (stats.sequence<N) {
        touch_frame_s f;
        int rc=touch_channel_next(&f,tick);
        assert(rc>=0);
        if (!rc || f.flags) continue;
        touch_frame_s expected=sample(stats.sequence);
        assert(!memcmp(&expected,&f,sizeof(f)));
    }
    assert(!pthread_join(thread,NULL));
    assert(stats.received+stats.lost==N && !stats.invalid && stats.received);
    touch_channel_close();
    touch_channel_detach();
    assert(!exists && !refs);
    puts("touch channel host checks passed");
    return 0;
}
