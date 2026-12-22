#ifndef GAOKUN_FRAME_QUEUE_H
#define GAOKUN_FRAME_QUEUE_H

#include <stdbool.h>
#include "input_service.h"

enum { TOUCH_HEADER = 0x8000, PRESS = 1, MOVE = 2, RELEASE = 3, CANCEL = 4 };
typedef struct { uint16_t state, x, y; } touch_record_t;
/* A zero id denotes an inactive slot. Sensor IDs distinguish fingers
 * reusing the same wire slot and never appear on the wire. */
typedef struct { uint32_t id; uint16_t x, y; } touch_slot_t;
typedef struct {
    touch_record_t records[1 + TOUCH_MAX_CONTACTS];
    touch_slot_t after[TOUCH_MAX_CONTACTS];
} edge_frame_t;

#define FRAME_CAPACITY 8
typedef struct {
    edge_frame_t frames[FRAME_CAPACITY];
    touch_slot_t delivered[TOUCH_MAX_CONTACTS];
    unsigned head, count, offset;
    unsigned drops, cancels, invalid;
} frame_queue_t;

void frame_push(frame_queue_t* q, const touch_frame_s* frame);
bool frame_pop(frame_queue_t* q, touch_record_t* record);

#endif
