// SPDX-License-Identifier: GPL-2.0
/* Maintenance process: no device_run(), IPC handlers, mailbox wakeups or
 * callbacks from the consumer. Only validated, complete stage-8 reports
 * reach lab_publish; the wire header may leave the payload unaligned. */
#ifndef Q8B_LAB_OFFLINE
#error Isolated maintenance builds only
#endif
#include "lab_ops.h"
#include "lab_trace.h"
#include "gaokun_hw.h"
#include "touch_channel.h"
#include "himax/himax_protocol.h"
#include "himax/hx_algo.h"
#include <string.h>

static struct hx_algo tracker;
static struct input_mt_pos candidates[HIMAX_MAX_TOUCH];
static uint16_t grid[HIMAX_PIXELS];
static uint32_t ids[TOUCH_MAX_CONTACTS], next_id;
static unsigned published, active, max_fingers;
static int sharing;

#if HIMAX_MAX_TOUCH != TOUCH_MAX_CONTACTS
#error Incompatible tracker and touch frame sizes
#endif

static void start_tracker(void) {
    memset(&tracker,0,sizeof(tracker));
    memset(ids,0,sizeof(ids));
    published = active = max_fingers = next_id = 0;
    hx_algo_init_defaults(&tracker);
    tracker.debounce_base = 0;
    tracker.track_start_debounce = 1;
    tracker.track_lost_frames = 2;
    tracker.macro_threshold = tracker.peak_threshold = 600;
}

int lab_publish(const uint8_t *frame, unsigned size) {
    if (!frame || size != HIMAX_REPORT_BYTES) return -1;
    /* burst8 is the transport-only baseline. sample adds solving + SHM. */
    if (!sharing) return 0;
    touch_frame_s out = {.timestamp_ms = (uint32_t)(hw_time()/1000U)};
    memcpy(grid,frame+HIMAX_STREAM_HEADER_BYTES,sizeof(grid));
    hx_preprocess_frame(&tracker,grid);
    int count = 0;
    if (tracker.filtered_max >= tracker.peak_threshold) {
        hx_detect_macro_zones(&tracker);
        hx_reject_palms(&tracker);
        hx_detect_peaks(&tracker);
        hx_expand_and_resolve(&tracker,candidates,&count);
    } else tracker.zone_count = tracker.peak_count = tracker.contact_count = 0;
    hx_track_contacts(&tracker,candidates,count);
    int stable = hx_count_stable_tracks(&tracker);
    if (stable && !tracker.touch_active) {
        if (++tracker.touch_start_frames >= tracker.track_start_debounce)
            tracker.touch_active = true;
    } else if (!stable) {
        tracker.touch_start_frames = 0;
        tracker.touch_active = false;
    }
    for (unsigned i=0;i<HIMAX_MAX_TOUCH;i++) {
        const struct hx_track *track = &tracker.tracks[i];
        if (!tracker.touch_active || !track->active || track->debounce) {
            ids[i] = 0;
            continue;
        }
        if (!ids[i] || (track->age == 1 && !track->missed)) {
            if (!++next_id) ++next_id;
            ids[i] = next_id;
        }
        out.contacts[out.count++] = (touch_contact_s){
            .id = ids[i], .slot = i,
            .x = track->x < 0 ? 0 : track->x > 2559 ? 2559 : track->x,
            .y = track->y < 0 ? 0 : track->y > 1599 ? 1599 : track->y,
        };
    }
    if (touch_channel_publish(&out)) return -1;
    /* End the finite stream before cleanup and console I/O. This only
     * publishes a shared-memory marker; no delay or IPC in the data path. */
    if (++published == TOUCH_SAMPLE_FRAMES) touch_channel_finish();
    if (out.count) active++;
    if (out.count > max_fingers) max_fingers = out.count;
    return 0;
}

int lab_sample(int share) {
    if (!share) return lab_burst(8);
    if (getuid() || getgid() || touch_channel_create()) return 2;
    int rc = 2, id = touch_channel_id();
    if (id < 0 || getpid() <= 0) goto close;
    start_tracker();
    LAB_TRACE("sample pid=%d shmid=%d consumer_window_ms=35000",getpid(),id);
    /* Wait before accessing the bus so a second terminal can attach. */
    uint64_t start = hw_time();
    for (unsigned i=0;i<500;i++) {
        uint64_t elapsed = hw_time()-start;
        if (elapsed >= 35000000ULL) break;
        usleep(200000);
    }
    if (hw_time()-start < 35000000ULL) goto close;
    if (lab_guard_check()) goto close;
    sharing = 1;
    rc = lab_burst(8);
    sharing = 0;
    LAB_TRACE("sample rc=%d published=%u active=%u max_contacts=%u",rc,published,active,max_fingers);
    if (!rc) usleep(200000);
close:
    touch_channel_close();
    return rc;
}
