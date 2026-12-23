/* SPDX-License-Identifier: GPL-2.0-only */
#pragma once
#include <stdint.h>
#include <unistd.h>
#include <ewoksys/kernel_tic.h>
#include <ewoksys/klog.h>
#define NSEC_PER_SEC 1000000000ULL
#define NSEC_PER_MSEC 1000000ULL

static inline uint64_t now_ns(void)
{
    uint64_t ns = 0;
    kernel_tic_nsec(&ns);
    return ns;
}
