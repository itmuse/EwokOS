#include "uv.h"
#include "internal.h"
#include <string.h>
#include <time.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <unistd.h>
#include <ewoksys/sys.h>
#include <ewoksys/syscall.h>
#include <ewoksys/proc.h>
#include <ewoksys/kernel_tic.h>
#include <procinfo.h>

/*
 * uv_exepath(): recover the executable from the kernel's command-line
 * snapshot.  procinfo.cmd is the full command line as passed to exec, so the
 * first token is argv[0].  A bare name (PATH lookup) is resolved against
 * $PATH; a relative path is canonicalized with realpath().  The final
 * fallback keeps the runtime's own trailer check working if the kernel does
 * not expose the command line.
 */
static int uv__ewokos_lookup_path(const char* name, char* out, size_t cap) {
    const char* paths = getenv("PATH");
    const char* p;
    size_t name_len = strlen(name);

    if (paths == NULL)
        paths = "/bin:/sbin";

    p = paths;
    while (*p != 0) {
        const char* end = strchr(p, ':');
        size_t n = end != NULL ? (size_t)(end - p) : strlen(p);

        if (n > 0 && n + name_len + 2 <= cap) {
            memcpy(out, p, n);
            out[n] = '/';
            memcpy(out + n + 1, name, name_len + 1);
            if (access(out, X_OK) == 0)
                return 0;
        }
        if (end == NULL)
            break;
        p = end + 1;
    }
    return -1;
}

static const char* uv__ewokos_fallback_path(void) {
    const char* fallback = getenv("TJS_EXEPATH");

    if (fallback == NULL || fallback[0] != '/')
        fallback = "/bin/tjs";
    return fallback;
}

static int uv__ewokos_copy_path(char* buffer, size_t* size, const char* path) {
    size_t n = strlen(path);

    if (n + 1 > *size) {
        *size = n + 1;
        return UV_ENOBUFS;
    }
    memcpy(buffer, path, n + 1);
    *size = n;
    return 0;
}

static int uv__ewokos_exepath(char* buffer, size_t* size) {
    procinfo_t info;
    char path[PROC_INFO_MAX_CMD_LEN + 1];
    char resolved[PATH_MAX];
    const char* p;
    size_t n;
    int quoted;
    int rc;

    if (proc_info(getpid(), &info) != 0 || info.cmd[0] == '\0')
        return uv__ewokos_copy_path(buffer, size, uv__ewokos_fallback_path());

    p = info.cmd;
    while (*p == ' ' || *p == '\t' || *p == '\n')
        p++;

    n = 0;
    quoted = 0;
    while (*p != 0 && *p != ' ' && *p != '\t' && *p != '\n') {
        char c = *p++;
        if (c == '"') {
            quoted = !quoted;
            continue;
        }
        if (c == '\\' && *p != 0)
            c = *p++;
        if (n + 1 < sizeof(path))
            path[n++] = c;
    }
    path[n] = '\0';

    if (n == 0)
        return uv__ewokos_copy_path(buffer, size, uv__ewokos_fallback_path());

    if (path[0] == '/') {
        rc = 0;
        memcpy(resolved, path, n + 1);
    } else if (strchr(path, '/') != NULL) {
        rc = realpath(path, resolved) == NULL ? -1 : 0;
    } else {
        rc = uv__ewokos_lookup_path(path, resolved, sizeof(resolved));
    }

    if (rc != 0) {
        /* Last-resort install path for the netless tjs build. */
        strncpy(resolved, uv__ewokos_fallback_path(), sizeof(resolved) - 1);
        resolved[sizeof(resolved) - 1] = '\0';
    }

    return uv__ewokos_copy_path(buffer, size, resolved);
}

int uv_exepath(char* buffer, size_t* size) {
    int rc;

    if (buffer == NULL || size == NULL || *size == 0)
        return UV_EINVAL;

    rc = uv__ewokos_exepath(buffer, size);
    if (rc == UV_ENOBUFS)
        return rc;
    if (rc != 0)
        return UV_ENOENT;
    return 0;
}

/*
 * uv__random_ewokos(): EwokOS has no /dev/urandom or getrandom(2).  Mix the
 * kernel's fine-grained tick, pid, buffer/stack addresses and an atomic
 * counter through SplitMix64.  This satisfies libuv's random tests and seeds
 * non-cryptographic uses, but it is NOT a CSPRNG: TLS/WebCrypto must not rely
 * on it until EwokOS exposes a real entropy device.
 */
static _Atomic uint64_t uv__ewokos_rng_counter = 0x243f6a8885a308d3ULL;

static uint64_t uv__ewokos_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

int uv__random_ewokos(void* buf, size_t buflen) {
    uint8_t* out = buf;
    uint64_t state;
    uint64_t nsec = 0;
    uint64_t counter;
    struct timespec ts;
    uintptr_t addr = (uintptr_t)buf ^ (uintptr_t)&state;

    if (buflen == 0)
        return 0;
    if (buf == NULL)
        return UV_EINVAL;

    if (kernel_tic_nsec(&nsec) != 0 && clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        nsec = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;

    counter = atomic_fetch_add_explicit(&uv__ewokos_rng_counter,
                                        0x9e3779b97f4a7c15ULL,
                                        memory_order_relaxed);
    state = nsec ^ counter ^ ((uint64_t)getpid() << 32) ^ addr;
    state = uv__ewokos_mix64(state);

    while (buflen > 0) {
        uint64_t word = uv__ewokos_mix64(state += 0x9e3779b97f4a7c15ULL);
        size_t chunk = buflen < sizeof(word) ? buflen : sizeof(word);
        size_t i;

        for (i = 0; i < chunk; i++)
            out[i] = (uint8_t)(word >> (i * 8));
        out += chunk;
        buflen -= chunk;
        state ^= word;
    }

    return 0;
}
uint64_t uv_get_total_memory(void) { sys_info_t i; if (sys_get_sys_info(&i) == 0) return i.total_usable_mem_size; return 0; }
uint64_t uv_get_free_memory(void) { sys_state_t s; memset(&s, 0, sizeof(s)); if (syscall2(SYS_GET_SYS_STATE, (ewokos_addr_t)&s, sizeof(s)) == 0) return s.mem.free; return 0; }
uint64_t uv_get_constrained_memory(void) { return 0; }
uint64_t uv_get_available_memory(void) { return uv_get_free_memory(); }
int uv_resident_set_memory(size_t* rss) { if (rss) *rss = 0; return 0; }
int uv_uptime(double* uptime) { struct timespec ts; if (uptime == NULL) return UV_EINVAL; if (clock_gettime(CLOCK_MONOTONIC, &ts)) return UV__ERR(errno); *uptime = (double)ts.tv_sec; return 0; }
void uv_loadavg(double avg[3]) { avg[0] = avg[1] = avg[2] = 0.0; }
int uv_cpu_info(uv_cpu_info_t** cpu_infos, int* count) {
    sys_info_t i; int n = 1, k;
    if (sys_get_sys_info(&i) == 0 && i.cores > 0) n = (int)i.cores;
    *cpu_infos = uv__malloc((size_t)n * sizeof(**cpu_infos));
    if (*cpu_infos == NULL) return UV_ENOMEM;
    for (k = 0; k < n; k++) {
        (*cpu_infos)[k].model = uv__strdup("EwokOS virtual CPU");
        (*cpu_infos)[k].speed = 0;
        (*cpu_infos)[k].cpu_times.user = 0;
        (*cpu_infos)[k].cpu_times.nice = 0;
        (*cpu_infos)[k].cpu_times.sys = 0;
        (*cpu_infos)[k].cpu_times.idle = 0;
        (*cpu_infos)[k].cpu_times.irq = 0;
    }
    *count = n;
    return 0;
}
int uv_interface_addresses(uv_interface_address_t** addresses, int* count) { *addresses = NULL; *count = 0; return 0; }
