#include <stdint.h>
static inline int32_t kernel_tic_nsec(uint64_t *ns) {
    static uint64_t ticks;
    *ns = (ticks += 1000);
    return 0;
}
