#ifndef Q8B_LAB_TRACE_H
#define Q8B_LAB_TRACE_H
#include <stdarg.h>
#include <stdio.h>
#if !defined(Q8B_LAB_TEST) && !defined(Q8B_PLATFORM_TEST)
#include <ewoksys/klog.h>
#endif

/* Process context only. SYS_KPRINT does not need a tty daemon, but the
 * loader can disable UART17. Keep an independent flushed maintenance
 * console (e.g. SSH) even on boards with the serial pins populated. */
static inline void lab_trace(const char *format, ...) {
    char line[384];
    va_list ap;
    va_start(ap, format);
    int n = vsnprintf(line, sizeof(line)-1, format, ap);
    va_end(ap);
    if (n <= 0) return;
    if ((unsigned)n >= sizeof(line)-1) n = sizeof(line)-2;
    if (line[n-1] != '\n') line[n++] = '\n';
    line[n] = 0;
#if !defined(Q8B_LAB_TEST) && !defined(Q8B_PLATFORM_TEST)
    kout(line, n);
#endif
    fputs(line, stdout);
    fflush(stdout);
}
#define LAB_TRACE(...) lab_trace(__VA_ARGS__)
#endif
