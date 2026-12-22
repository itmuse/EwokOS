/* Private maintenance transport. No device memory or DMA descriptors are
 * shared. One writer, read-only consumers, no backpressure or IPC to writer. */
#include "touch_channel.h"
#include <string.h>
#ifndef TOUCH_CHANNEL_TEST
#include "gaokun_hw.h"
#include <ewoksys/proc.h>
#include <sys/shm.h>
#endif

#define MAGIC 0x54434832U
#define RING 16U
#define STALE_US 350000U
#define LOAD(p) __atomic_load_n((p),__ATOMIC_ACQUIRE)
#define STORE(p,v) __atomic_store_n((p),(v),__ATOMIC_RELEASE)
typedef struct {
    uint32_t stamp, words[sizeof(touch_frame_s)/4], time_lo, time_hi;
} slot_t;
typedef struct {
    uint32_t magic, pid, uuid, id, head, closed, final_seq;
    slot_t slots[RING];
    /* Reserved, outside payload. SYS_GET_PROC must refuse this destination. */
    procinfo_t readonly_probe;
} ring_t;
typedef char fits_page[(sizeof(ring_t) <= 4096 && sizeof(touch_frame_s)%4 == 0) ? 1 : -1];
static ring_t *writer;
static const ring_t *reader;
static int id = -1;
static uint32_t cursor, owner, generation;
static uint64_t last;
static int stalled;
static touch_channel_stats_t stats;

static int channel_key(uint32_t uuid) {
    return (int)(0x54000000U | (uuid & 0xffffffU));
}

int touch_channel_create(void) {
    int pid = getpid();
    uint32_t uuid = proc_get_uuid(pid);
    if (writer || reader || getuid() || getgid() || pid <= 0 || !uuid) return -1;
    int n = shmget(channel_key(uuid),sizeof(ring_t),IPC_CREAT|IPC_EXCL|0640);
    if (n < 0) return -1;
    ring_t *r = shmat(n,NULL,0);
    if (!r || r == (void *)-1) {
        shmctl(n,IPC_RMID,NULL);
        return -1;
    }
    memset(r,0,sizeof(*r));
    r->pid = pid;
    r->uuid = uuid;
    r->id = n;
    STORE(&r->magic,MAGIC);
    writer = r;
    id = n;
    return 0;
}

int touch_channel_id(void) { return id; }

static int valid(const touch_frame_s *f) {
    if (f->count > TOUCH_MAX_CONTACTS || (f->flags & ~TOUCH_FRAME_CANCEL) ||
        (f->count && f->flags)) return 0;
    unsigned mask = 0;
    for (unsigned i = 0; i < f->count; i++) {
        const touch_contact_s *c = &f->contacts[i];
        if (!c->id || c->slot >= TOUCH_MAX_CONTACTS || c->x >= 2560 || c->y >= 1600 ||
                (mask & (1U << c->slot))) return 0;
        mask |= 1U << c->slot;
    }
    return 1;
}

int touch_channel_publish(const touch_frame_s *f) {
    if (!writer || LOAD(&writer->final_seq) || writer->head >= 0x7fffffffU) return -1;
    touch_frame_s clean = {0};
    if (!f || !valid(f)) clean.flags = TOUCH_FRAME_CANCEL;
    else {
        clean.timestamp_ms = f->timestamp_ms;
        clean.flags = f->flags;
        clean.count = f->count;
        memcpy(clean.contacts,f->contacts,f->count*sizeof(touch_contact_s));
    }
    uint32_t words[sizeof(clean)/4];
    memcpy(words,&clean,sizeof(words));
    uint64_t now = hw_time();
    uint32_t seq = writer->head + 1U;
    slot_t *s = &writer->slots[seq % RING];
    STORE(&s->stamp,2U*seq-1U);
    /* Each payload word is atomic. A reader seeing even one overwritten
     * word acquires the preceding odd stamp before its second stamp load. */
    for (unsigned i=0; i<sizeof(words)/4; i++) STORE(&s->words[i],words[i]);
    STORE(&s->time_lo,(uint32_t)now);
    STORE(&s->time_hi,(uint32_t)(now>>32));
    STORE(&s->stamp,2U*seq);
    STORE(&writer->head,seq);
    return f && !valid(f) ? -1 : 0;
}

/* Release the finite stream before the sampler enters hardware teardown.
 * This commits the last published sequence without destroying its slot. */
void touch_channel_finish(void) {
    if (writer && !LOAD(&writer->final_seq))
        STORE(&writer->final_seq,LOAD(&writer->head));
}

void touch_channel_close(void) {
    if (!writer) return;
    STORE(&writer->closed,1);
    for (unsigned i=0; i<RING; i++) {
        STORE(&writer->slots[i].stamp,0);
        for (unsigned j=0; j<sizeof(touch_frame_s)/4; j++)
            STORE(&writer->slots[i].words[j],0);
    }
    shmdt(writer);
    writer = NULL;
    id = -1;
}

int touch_channel_attach(int pid, int shmid) {
    procinfo_t p;
    if (reader || writer || getuid()!=1 || getgid() || pid<=0 || shmid<=0 ||
        proc_info(pid,&p) || p.uid || p.gid || !p.uuid || p.type!=TASK_TYPE_PROC ||
        shmget(channel_key(p.uuid),sizeof(ring_t),0)!=shmid) return -1;
    const ring_t *r = shmat(shmid,NULL,0);
    if (!r || r==(void *)-1) return -1;
    /* shmat flags are ignored by EwokOS. Non-root, same group, 0640 =>
     * AP_RW_R. Check the kernel rejects a copyout to the very same page. */
    if (LOAD(&r->magic)!=MAGIC || r->pid!=(unsigned)pid || r->uuid!=p.uuid ||
        r->id!=(unsigned)shmid || LOAD(&r->closed) ||
        !proc_info(pid,(procinfo_t *)&r->readonly_probe) ||
        !proc_check_uuid(pid,p.uuid)) {
        shmdt((void *)r);
        return -1;
    }
    reader = r;
    owner = pid;
    generation = p.uuid;
    memset(&stats,0,sizeof(stats));
    cursor = 0;
    last = 0;
    stalled = 0;
    return 0;
}

void touch_channel_detach(void) {
    if (reader) shmdt((void *)reader);
    reader = NULL;
}

const touch_channel_stats_t *touch_channel_stats(void) { return &stats; }

int touch_channel_complete(int outcome) {
    return outcome == TOUCH_EOS && stats.sequence == TOUCH_SAMPLE_FRAMES &&
           stats.received == TOUCH_SAMPLE_FRAMES && !stats.lost &&
           !stats.invalid && !stats.stalls;
}

/* A closed segment without a finish marker is a failed stream, even if
 * exactly the expected number of frames has already been observed. */
int touch_channel_next(touch_frame_s *out, uint64_t now) {
    if (!reader || !out || !proc_check_uuid(owner,generation))
        return TOUCH_SOURCE_LOST;
    uint32_t closed = LOAD(&reader->closed);
    uint32_t final = LOAD(&reader->final_seq);
    uint32_t head = LOAD(&reader->head);
    if (head < cursor || head > 0x7fffffffU || (final && final != head))
        return TOUCH_SOURCE_LOST;
    if (final && cursor == final) return TOUCH_EOS;
    if (closed) return TOUCH_SOURCE_LOST;
    *out = (touch_frame_s){.flags=TOUCH_FRAME_CANCEL};
    if (head-cursor > RING) {
        stats.lost += head-cursor-1;
        cursor = head-1;
        return 1;
    }
    if (head != cursor) {
        uint32_t seq = cursor+1;
        const slot_t *s = &reader->slots[seq%RING];
        if (LOAD(&s->stamp)==2U*seq) {
            uint32_t words[sizeof(*out)/4];
            for (unsigned i=0; i<sizeof(words)/4; i++) words[i]=LOAD(&s->words[i]);
            uint64_t published = ((uint64_t)LOAD(&s->time_hi)<<32) | LOAD(&s->time_lo);
            if (LOAD(&s->stamp)==2U*seq && !LOAD(&reader->closed)) {
                cursor = stats.sequence = seq;
                memcpy(out,words,sizeof(words));
                if (!valid(out) || !published || (now>=published && now-published>STALE_US)) {
                    stats.invalid++;
                    *out = (touch_frame_s){.flags=TOUCH_FRAME_CANCEL};
                    return 1;
                }
                stats.received++;
                stats.latency_us = now > published ? (unsigned)(now-published) : 0;
                stats.sum_us += stats.latency_us;
                if (stats.latency_us > stats.max_us) stats.max_us = stats.latency_us;
                last = now;
                stalled = 0;
                return 1;
            }
        }
        stats.retries++;
    }
    if (!stalled && last && now>=last && now-last>STALE_US) {
        /* Publication may have raced this poll. Retry before diagnosing
         * a gap, including a terminal marker arriving after the head. */
        if (LOAD(&reader->final_seq) || LOAD(&reader->head) != head) return TOUCH_IDLE;
        stalled = 1;
        if (!stats.stalls) stats.first_stall_seq = stats.sequence;
        stats.stalls++;
        return 1;
    }
    return 0;
}
