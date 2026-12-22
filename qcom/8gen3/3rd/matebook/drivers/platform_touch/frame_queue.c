#include <string.h>
#include "frame_queue.h"

static const touch_slot_t* latest(const frame_queue_t* q) {
    if (!q->count)
        return q->delivered;
    return q->frames[(q->head + q->count - 1) % FRAME_CAPACITY].after;
}

/* Reserve full frames. Even a ten-finger replacement never splits a
 * header from its payload or uses a wire slot twice in a single frame. */
static void emit(frame_queue_t* q, const touch_slot_t* next, unsigned end) {
    const touch_slot_t* prev = latest(q);
    edge_frame_t* frame = &q->frames[(q->head + q->count) % FRAME_CAPACITY];
    unsigned n = 0;
    for (unsigned i = 0; i < TOUCH_MAX_CONTACTS; ++i) {
        unsigned act;
        const touch_slot_t* pos = &next[i];
        if (!next[i].id && prev[i].id) {
            act = end;
            pos = &prev[i];
            if (act == CANCEL)
                q->cancels++;
        } else if (next[i].id && !prev[i].id) {
            act = PRESS;
        } else if (next[i].id && (next[i].x != prev[i].x || next[i].y != prev[i].y)) {
            act = MOVE;
        } else {
            continue;
        }
        frame->records[++n] = (touch_record_t){TOUCH_HEADER | (act << 8) | i, pos->x, pos->y};
    }
    if (n) {
        frame->records[0] = (touch_record_t){TOUCH_HEADER, n, 0};
        memcpy(frame->after, next, sizeof(frame->after));
        q->count++;
    }
}

static bool decode(const touch_frame_s* frame, touch_slot_t* next) {
    if (frame->count > TOUCH_MAX_CONTACTS)
        return false;
    for (unsigned i = 0; i < frame->count; ++i) {
        const touch_contact_s* c = &frame->contacts[i];
        if (!c->id || c->slot >= TOUCH_MAX_CONTACTS || next[c->slot].id ||
                c->x >= 2560 || c->y >= 1600)
            return false;
        next[c->slot] = (touch_slot_t){c->id, c->x, c->y};
    }
    return true;
}

void frame_push(frame_queue_t* q, const touch_frame_s* frame) {
    touch_slot_t next[TOUCH_MAX_CONTACTS] = {0}, interim[TOUCH_MAX_CONTACTS];
    bool cancel = !frame || (frame->flags & TOUCH_FRAME_CANCEL);
    if (!cancel && !decode(frame, next)) {
        q->invalid++;
        cancel = true;
    }
    const touch_slot_t* prev = latest(q);
    if (!cancel && !memcmp(prev, next, sizeof(next)))
        return;
    memcpy(interim, prev, sizeof(interim));
    bool reused = false;
    for (unsigned i = 0; i < TOUCH_MAX_CONTACTS; ++i) {
        if (next[i].id && prev[i].id && prev[i].id != next[i].id) {
            interim[i] = (touch_slot_t){0};
            reused = true;
        }
    }
    if (cancel || q->count + 1u + reused > FRAME_CAPACITY) {
        /* The reader must finish any frame whose header it already saw.
         * Cancel that resulting state, then resync from the newest sample. */
        unsigned keep = q->offset != 0;
        q->drops += q->count - keep;
        q->count = keep;
        memset(interim, 0, sizeof(interim));
        emit(q, interim, CANCEL);
        if (cancel)
            return;
    } else if (reused) {
        emit(q, interim, CANCEL);
    }
    emit(q, next, RELEASE);
}

bool frame_pop(frame_queue_t* q, touch_record_t* record) {
    if (!q->count)
        return false;
    const edge_frame_t* frame = &q->frames[q->head];
    *record = frame->records[q->offset++];
    if (q->offset > frame->records[0].x) {
        memcpy(q->delivered, frame->after, sizeof(q->delivered));
        q->offset = 0;
        q->head = (q->head + 1) % FRAME_CAPACITY;
        q->count--;
    }
    return true;
}
