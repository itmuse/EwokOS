#ifndef GAOKUN3_TOUCH_SENSOR_H
#define GAOKUN3_TOUCH_SENSOR_H

/* Applied at a frame boundary, without reprobe or resetting live tracks. */
int gaokun_himax_mode(const char *name);
void gaokun_himax_init(void);
void gaokun_himax_poll(void);
/* Remaining time until the next poll, rounded up to whole microseconds. */
unsigned gaokun_himax_delay_us(void);
/* Read-only snapshot, no bus access. */
void gaokun_himax_status(char *buf, unsigned size);
#endif
