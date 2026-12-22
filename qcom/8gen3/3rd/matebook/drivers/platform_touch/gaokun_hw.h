/* Gaokun3 touch transport: EwokOS device mappings and monotonic timing. */
#ifndef GAOKUN_TOUCH_HW_H
#define GAOKUN_TOUCH_HW_H
#include <stdint.h>
#include <unistd.h>
#include <ewoksys/kernel_tic.h>
#include <ewoksys/klog.h>
#include <ewoksys/sys.h>
#include <ewoksys/syscall.h>

static inline unsigned hw_page_size(void) {
    sys_info_t info;
    return sys_get_sys_info(&info) == 0 ? info.page_size : 0;
}

static inline uintptr_t hw_device_map(uintptr_t va, uintptr_t pa, unsigned size) {
    return syscall3(SYS_MEM_MAP, va, pa, size) == va ? va : 0;
}

static inline uint32_t hw_rd(uintptr_t base, unsigned offset) {
    uint32_t value = *(volatile uint32_t*)(base + offset);
    __asm__ volatile("dmb oshld" ::: "memory");
    return value;
}
static inline void hw_wr(uintptr_t base, unsigned offset, uint32_t value) {
    __asm__ volatile("dmb oshst" ::: "memory");
    *(volatile uint32_t*)(base + offset) = value;
    __asm__ volatile("dsb sy" ::: "memory");
}

/* GENI needs precise 1-10 us FIFO polling. Bound the spin even if the
 * counter stalls. Park for the longer reset and panel settling intervals. */
static inline void hw_delay(unsigned us) {
    uint64_t start;
    if (us > 200U || kernel_tic_fine_cnt(&start) != 0 ||
        kernel_tic_spin_until(start, (uint64_t)us * 1000U, 100000U) != 0)
        usleep(us);
}

static inline uint64_t hw_time(void) {
    uint64_t ns = 0;
    (void)kernel_tic_nsec(&ns);
    return ns / 1000U;
}
#endif
