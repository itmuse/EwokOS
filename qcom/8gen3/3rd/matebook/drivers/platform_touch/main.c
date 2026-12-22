#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <ewoksys/ipc.h>
#include <ewoksys/proc.h>
#include <ewoksys/vdevice.h>
#include <ewoksys/vfs.h>
#include "frame_queue.h"
#include "sensor.h"
#include "himax_native_transport.h"

static frame_queue_t queue;
static bool resync;
static unsigned contacts, samples, records_read, contact_frames;

/* Single-task device_run: read IPC can interrupt the sampler. Only protect
 * the queue mutation; never sleep or do SPI/VFS I/O with IPC disabled. */
void q8b_input_touch_frame(const touch_frame_s* frame) {
    if (ipc_disable() != 0) {
        resync = true;
        return;
    }
    if (resync) {
        frame_push(&queue, NULL);
        resync = false;
    }
    unsigned invalid = queue.invalid;
    frame_push(&queue, frame);
    contacts = frame && !(frame->flags & TOUCH_FRAME_CANCEL) && invalid == queue.invalid ?
            frame->count : 0;
    samples++;
    if (contacts) contact_frames++;
    ipc_enable();
}

static int touch_read(vdevice_t* dev, int fd, int from, fsinfo_t* node,
        void* buf, int size, off_t offset, void* p) {
    touch_record_t record;
    if (size < (int)sizeof(record))
        return -1;
    if (!frame_pop(&queue, &record))
        return VFS_ERR_RETRY;
    records_read++;
    memcpy(buf, &record, sizeof(record));
    return sizeof(record);
}

static uint32_t touch_poll(vdevice_t* dev, int fd, int from, fsinfo_t* node, void* p) {
    return queue.count ? VFS_EVT_RD : 0;
}

static char* touch_cmd(vdevice_t* dev, int from, int argc, char** argv, void* p) {
    if (argc == 2 && !strcmp(argv[0], "mode")) {
        if (gaokun_himax_mode(argv[1]) != 0)
            return NULL;
    } else if ((argc == 1 && (!strcmp(argv[0], "recover") || !strcmp(argv[0], "stop-dma"))) ||
               ((argc == 1 || argc == 2) && !strcmp(argv[0], "start-dma"))) {
        procinfo_t caller;
        if (from <= 0 || proc_info(from, &caller) || caller.uid != 0) return NULL;
        if (!strcmp(argv[0], "start-dma")) {
            if (gaokun_himax_start_dma(argc == 2 ? argv[1] : NULL)) return NULL;
        } else if (!strcmp(argv[0], "stop-dma")) {
            if (gaokun_himax_stop_dma()) return NULL;
        } else if (gaokun_himax_queue_recovery()) return NULL;
    } else if (argc != 1 || strcmp(argv[0], "status"))
        return NULL;
    /* Format in place. IPC stacks must not hold full diagnostic buffers. */
    const unsigned size = 3072;
    char* result = malloc(size);
    if (!result) return NULL;
    gaokun_himax_status(result, size);
    unsigned used = strlen(result);
    gaokun_himax_transport_status(result + used, size - used);
    used = strlen(result);
    snprintf(result + used, size - used, "contacts=%u samples=%u records_read=%u "
            "queue=%u drops=%u cancels=%u invalid_frames=%u contact_frames=%u",
            contacts, samples, records_read, queue.count,
            queue.drops, queue.cancels, queue.invalid, contact_frames);
    return result;
}

static int touch_loop(vdevice_t* dev, void* p) {
    static bool started;
    if (!started) {
        gaokun_himax_init();
        started = true;
    }
    gaokun_himax_poll();
    if (resync)
        q8b_input_touch_frame(NULL);
    if (queue.count)
        vfs_wakeup(dev->mnt_info.node, VFS_EVT_RD);
    unsigned delay = gaokun_himax_delay_us();
    usleep(delay < 1000 ? 1000 : delay);
    return 0;
}

int main(int argc, char** argv) {
    /* Legacy scripts must never silently opt into the new, deferred route. */
    if (argc > 2) {
        if (argc != 3)
            return 1;
        if (!strcmp(argv[2], "--dma-identity"))
            gaokun_himax_request_dma();
        else if (!strcmp(argv[2], "--dma-report") || !strcmp(argv[2], "--dma-report-test")) {
            fprintf(stderr, "platform_touch: report DMA quarantined, using FIFO\n");
            gaokun_himax_request_reports(!strcmp(argv[2], "--dma-report-test"));
        }
        else if (!strcmp(argv[2], "--dma-report-manual"))
            gaokun_himax_manual_reports();
        else if (!strcmp(argv[2], "--dma-smmu"))
            fprintf(stderr, "platform_touch: --dma-smmu unvalidated, using FIFO\n");
        else
            return 1;
    }
    vdevice_t dev = {0};
    strcpy(dev.desc, "gaokun3_platform_touch");
    dev.read = touch_read;
    dev.check_poll_events = touch_poll;
    dev.cmd = touch_cmd;
    dev.loop_step = touch_loop;
    return device_run(&dev, argc > 1 ? argv[1] : "/dev/touch0", FS_TYPE_CHAR, 0444, false);
}
