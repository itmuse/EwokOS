#include <assert.h>
#include <stdio.h>
#include "frame_queue.h"

static frame_queue_t q;
static void expect(unsigned state, unsigned x, unsigned y) {
    touch_record_t r;
    assert(frame_pop(&q, &r));
    assert(r.state == state && r.x == x && r.y == y);
}

int main(void) {
    touch_record_t r;
    assert(sizeof(r) == 6 && !frame_pop(&q, &r));
    touch_frame_s f = {.count=2, .contacts={{12, 5, 2559, 1599}, {7, 0, 25, 32}}};
    frame_push(&q, &f);
    frame_push(&q, &f);
    expect(0x8000, 2, 0);
    expect(0x8100, 25, 32);
    expect(0x8105, 2559, 1599);
    assert(!frame_pop(&q, &r));
    f.count = 1;
    f.contacts[0].x = 77;
    frame_push(&q, &f);
    expect(0x8000, 2, 0);
    expect(0x8300, 25, 32);
    expect(0x8205, 77, 1599);
    f.contacts[0].id++;
    frame_push(&q, &f);
    expect(0x8000, 1, 0);
    expect(0x8405, 77, 1599);
    expect(0x8000, 1, 0);
    /* Reader took the press header before the producer overran it. */
    for (unsigned i = 1; i <= FRAME_CAPACITY; ++i) {
        f.contacts[0].x = 77 + i;
        frame_push(&q, &f);
    }
    assert(q.drops == FRAME_CAPACITY - 1);
    expect(0x8105, 77, 1599);
    expect(0x8000, 1, 0);
    expect(0x8405, 77, 1599);
    expect(0x8000, 1, 0);
    expect(0x8105, 77 + FRAME_CAPACITY, 1599);
    f.flags = TOUCH_FRAME_CANCEL;
    frame_push(&q, &f);
    expect(0x8000, 1, 0);
    expect(0x8405, 77 + FRAME_CAPACITY, 1599);
    assert(!frame_pop(&q, &r));
    f.flags = 0;
    f.count = TOUCH_MAX_CONTACTS;
    for (unsigned i = 0; i < f.count; i++)
        f.contacts[i] = (touch_contact_s){i+1, i, i, i};
    frame_push(&q, &f);
    expect(0x8000, 10, 0);
    f.count++;
    frame_push(&q, &f);
    for (unsigned i = 0; i < 10; i++)
        expect(0x8100 + i, i, i);
    expect(0x8000, 10, 0);
    for (unsigned i = 0; i < 10; i++)
        expect(0x8400 + i, i, i);
    assert(q.invalid == 1 && !frame_pop(&q, &r));
    puts("platform_touch: multitouch, release, reuse, overflow and cancel PASS");
}
