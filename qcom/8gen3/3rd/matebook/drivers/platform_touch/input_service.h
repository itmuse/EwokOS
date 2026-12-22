#ifndef GAOKUN3_TOUCH_INPUT_SERVICE_H
#define GAOKUN3_TOUCH_INPUT_SERVICE_H
#include <stdint.h>

#define TOUCH_FRAME_CANCEL 1U
#define TOUCH_MAX_CONTACTS 10U

/* Internal complete frames, in native sensor coordinates. xtouch handles
 * orientation after conversion to the device's six-byte record stream. */
typedef struct {
	uint32_t id, slot, x, y;
} touch_contact_s;

typedef struct {
	uint32_t timestamp_ms, flags, count;
	touch_contact_s contacts[TOUCH_MAX_CONTACTS];
} touch_frame_s;

void q8b_input_touch_frame(const touch_frame_s *frame);
#endif
