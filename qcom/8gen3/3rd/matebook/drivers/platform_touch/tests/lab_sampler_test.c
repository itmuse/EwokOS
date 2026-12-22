/* Real signal processing, unaligned report, mock bounded burst + channel.
 * Neither a device server nor an IPC subsystem is linked into this test. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define Q8B_LAB_OFFLINE
#define Q8B_LAB_TEST
#define GAOKUN_TOUCH_HW_H
static int uid, gid, deny, create_error, publish_error, closes, runs, writes;
static uint64_t now;
static int getpid(void) { return 42; }
static int getuid(void) { return uid; }
static int getgid(void) { return gid; }
static void usleep(unsigned usec) { now += usec; }
static uint64_t hw_time(void) { return now; }
#include "../lab_sampler.c"

static touch_frame_s last;
static unsigned finished, fail_final;
void touch_channel_finish(void) {
    assert(sharing && published == TOUCH_SAMPLE_FRAMES && !finished);
    finished++;
}
int lab_guard_check(void) { return deny; }
int touch_channel_create(void) { return create_error; }
int touch_channel_id(void) { return 7; }
void touch_channel_close(void) { closes++; }
int touch_channel_publish(const touch_frame_s *frame) {
    assert(frame->timestamp_ms == now/1000);
    writes++;
    last = *frame;
    return publish_error || (fail_final && published+1 == TOUCH_SAMPLE_FRAMES);
}

static int send_report(unsigned touch) {
    static uint16_t words[HIMAX_REPORT_BYTES/2];
    static uint8_t wire[HIMAX_REPORT_BYTES+1];
    words[0] = HIMAX_STREAM_MARKER;
    words[1] = 0;
    for (unsigned i=0;i<HIMAX_PIXELS;i++) words[2+i] = 0x8000;
    if (touch)
        for (int y=-1;y<=1;y++)
            for (int x=-1;x<=1;x++)
                words[2+(8+y)*HIMAX_COLS+9+x] += 3200 >> (!!x + !!y);
    for (unsigned i=2;i<sizeof(words)/2;i++) words[1] -= words[i];
    memcpy(wire+1,words,sizeof(words));
    now += 15000;
    return lab_publish(wire+1,sizeof(words));
}

int lab_burst(unsigned stage) {
    assert(stage == 8);
    runs++;
    if (!sharing) return send_report(0);
    assert(now == 35000000);
    if (send_report(0)) return 1;
    assert(!last.count);
    assert(!send_report(1) && last.count == 1 && last.contacts[0].id);
    unsigned id = last.contacts[0].id;
    assert(!send_report(1) && last.contacts[0].id == id);
    while (published < TOUCH_SAMPLE_FRAMES-1) assert(!send_report(0));
    assert(!last.count && !finished);
    if (send_report(0)) return 1;
    assert(finished == 1);
    now += 800000; /* Route cleanup and logging can exceed the stall limit. */
    return 0;
}
int main(void) {
    assert(lab_publish(NULL,0) && !lab_sample(0) && !writes && !closes);
    uid=1; assert(lab_sample(1));
    uid=0; gid=1; assert(lab_sample(1));
    gid=0; create_error=1; assert(lab_sample(1) && !closes && runs==1);
    create_error=0; deny=1; now=0;
    assert(lab_sample(1) && closes==1 && runs==1 && !writes);
    deny=0; publish_error=1; now=0;
    assert(lab_sample(1) && closes==2 && runs==2 && writes==1 && !sharing);
    publish_error=0; now=0; fail_final=1;
    assert(lab_sample(1) && !finished && published == TOUCH_SAMPLE_FRAMES-1);
    fail_final=0; now=0; writes=0;
    assert(!lab_sample(1) && closes==4 && runs==4 && writes==TOUCH_SAMPLE_FRAMES && !sharing);
    assert(finished == 1 && published == TOUCH_SAMPLE_FRAMES && active >= 2 && max_fingers == 1);
    puts("Independent sampler and SHM handoff passed");
    return 0;
}
