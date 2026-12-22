#ifndef GK_TOUCH_CHANNEL_H
#define GK_TOUCH_CHANNEL_H
#include "input_service.h"

/* Single writer, no callbacks to the sampler and no descriptor sharing. */
int touch_channel_create(void);
int touch_channel_id(void);
int touch_channel_publish(const touch_frame_s *frame);
void touch_channel_finish(void);
void touch_channel_close(void);

/* Reader attaches exactly once. A dead owner never implicitly reconnects. */
typedef struct {
    unsigned received, lost, retries, invalid, stalls, sequence;
    unsigned first_stall_seq; /* last sequence delivered before the first gap */
    unsigned latency_us, max_us;
    uint64_t sum_us;
} touch_channel_stats_t;
enum { TOUCH_SOURCE_LOST = -1, TOUCH_EOS = -2, TOUCH_IDLE = 0, TOUCH_FRAME = 1 };
#define TOUCH_SAMPLE_FRAMES 1000U
int touch_channel_complete(int outcome);
int touch_channel_attach(int pid, int shmid);
int touch_channel_next(touch_frame_s *frame, uint64_t now_us);
const touch_channel_stats_t *touch_channel_stats(void);
void touch_channel_detach(void);
#endif
