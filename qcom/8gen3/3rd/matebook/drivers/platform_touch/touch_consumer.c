/* Opt-in maintenance endpoint. The sampling process never receives IPC,
 * never hosts the device and never shares SPI registers or DMA memory. */
#include "touch_channel.h"
#include "frame_queue.h"
#include "gaokun_hw.h"
#include <ewoksys/vdevice.h>
#include <ewoksys/proc.h>
#include <ewoksys/vfs.h>
#include <ewoksys/ipc.h>
#include <errno.h>
#include <sys/stat.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#define PATH_LAB "/dev/touchlab0"
static int pid, segment, attached, ended, outcome;
static uint64_t began, stopped, progress;
static frame_queue_t queue;
static unsigned contacts, reads, with_contact;

static int read_record(vdevice_t *dev, int fd, int from, fsinfo_t *node,
                       void *buf, int size, off_t offset, void *arg) {
    touch_record_t record;
    if (!attached && !ended) return -1;
    if (size < (int)sizeof(record)) return -1;
    if (!frame_pop(&queue,&record)) return ended ? 0 : VFS_ERR_RETRY;
    memcpy(buf,&record,sizeof(record));
    reads++;
    return sizeof(record);
}

static uint32_t poll_records(vdevice_t *dev, int fd, int from, fsinfo_t *node, void *arg) {
    return queue.count || ended ? VFS_EVT_RD : 0;
}

static char *status(vdevice_t *dev, int from, int argc, char **argv, void *arg) {
    if (argc!=1 || strcmp(argv[0],"status")) return NULL;
    const touch_channel_stats_t *s = touch_channel_stats();
    char *buf = malloc(512);
    if (!buf) return NULL;
    snprintf(buf,512,"worker=%d readonly=%d ended=%d sequence=%u received=%u lost=%u "
        "retries=%u invalid=%u stalls=%u first_stall_seq=%u publish_to_read_us=%u mean_us=%u max_us=%u "
        "contacts=%u contact_frames=%u records_read=%u queue=%u drops=%u cancels=%u",
        pid,attached || ended,ended,s->sequence,s->received,s->lost,s->retries,
        s->invalid,s->stalls,s->first_stall_seq,s->latency_us,
        s->received ? (unsigned)(s->sum_us/s->received) : 0,s->max_us,
        contacts,with_contact,reads,queue.count,queue.drops,queue.cancels);
    return buf;
}

static int attach_reader(vdevice_t *dev, ewokos_addr_t node, void *arg) {
    /* Mount the private root node first, then drop root permanently before
     * shmat. A failed readonly check must stop the service. */
    if (setuid(1) || touch_channel_attach(pid,segment)) {
        puts("touch_consumer: read-only attach refused");
        return -1;
    }
    began = hw_time();
    attached = 1;
    puts("touch_consumer: attached readonly=1");
    return 0;
}

static int consume(vdevice_t *dev, void *arg) {
    uint64_t now = hw_time();
    if (ended) {
        /* A finite run needs no registration/teardown rendezvous. Allow
         * a bounded grace interval only for pending touch records. */
        if (!queue.count || now-stopped >= 200000U) dev->terminated = true;
        usleep(20000);
        return 0;
    }
    int wake = 0;
    /* Keep the critical section bounded even under a producer flood. */
    if (ipc_disable()) {
        usleep(2000);
        return 0;
    }
    for (unsigned i=0; i<16; ++i) {
        touch_frame_s frame;
        now = hw_time();
        int rc = touch_channel_next(&frame,now);
        if (rc < 0 || (!rc && (progress ? now-progress>2000000U : now-began>50000000U))) {
            outcome = rc;
            touch_frame_s release = {0};
            frame_push(&queue,rc == TOUCH_EOS ? &release : NULL);
            contacts = 0;
            ended = wake = 1;
            stopped = now;
            break;
        }
        if (!rc) break;
        progress = now;
        frame_push(&queue,&frame);
        contacts = frame.count;
        if (contacts) with_contact++;
        wake |= queue.count != 0;
    }
    ipc_enable();
    if (ended) {
        touch_channel_detach();
        attached = 0;
    }
    if (wake) vfs_wakeup(dev->mnt_info.node,VFS_EVT_RD);
    usleep(progress ? 2000 : 10000);
    return 0;
}

static int positive(const char *p) {
    unsigned n = 0;
    for (; *p; p++) {
        if (*p<'0' || *p>'9' || n>(2147483647U-(unsigned)(*p-'0'))/10U) return 0;
        n = 10U*n+(unsigned)(*p-'0');
    }
    return n;
}

static int absent(const char *path) {
    struct stat st;
    errno = 0;
    return stat(path,&st)<0 && errno==ENOENT;
}

int main(int argc, char **argv) {
    if (argc!=3 || getuid() || getgid() || !(pid=positive(argv[1])) ||
            !(segment=positive(argv[2])) ||
            !absent(PATH_LAB) || !absent("/dev/touch0") || !absent("/dev/x")) return 1;
    procinfo_t p;
    if (proc_info(pid,&p) || p.uid || p.gid || p.type!=TASK_TYPE_PROC) return 1;
    p.cmd[sizeof(p.cmd)-1]=0;
    char *name = strrchr(p.cmd,'/');
    name = name ? name+1 : p.cmd;
    if (strcmp(name,"touch_dma_lab_exclusive sample --exclusive") &&
        strcmp(name,"touch_dma_lab_exclusive sample --exclusive ")) return 1;
    vdevice_t dev = {0};
    strcpy(dev.desc,"touch_consumer");
    dev.read = read_record;
    dev.check_poll_events = poll_records;
    dev.cmd = status;
    dev.mounted = attach_reader;
    dev.loop_step = consume;
    int rc = device_run(&dev,PATH_LAB,FS_TYPE_CHAR,0400,false);
    touch_channel_detach();
    const touch_channel_stats_t *s = touch_channel_stats();
    const char *reason = !ended ? "interrupted" : outcome == TOUCH_EOS ? "eos" :
        outcome == TOUCH_SOURCE_LOST ? "source-lost" : "timeout";
    int ok = !rc && ended && touch_channel_complete(outcome);
    printf("touch_consumer: ended=%d reason=%s complete=%d sequence=%u received=%u lost=%u invalid=%u "
        "stalls=%u first_stall_seq=%u mean_us=%u max_us=%u contact_frames=%u records_read=%u\n",
        ended,reason,ok,s->sequence,s->received,s->lost,s->invalid,s->stalls,s->first_stall_seq,
        s->received ? (unsigned)(s->sum_us/s->received) : 0,s->max_us,with_contact,reads);
    return !ok;
}
