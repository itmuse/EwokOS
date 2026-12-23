#ifndef _SPAWN_H
#define _SPAWN_H

/*
 * EwokOS has no posix_spawn().  libuv's unix/process.c compiles the
 * posix_spawn path unconditionally on non-Linux platforms, so provide the
 * type surface and no-op entry points here.  posix_spawn() returns ENOSYS,
 * which makes libuv fall back to its fork()/execve() path.
 */

#include <sys/types.h>
#include <signal.h>
#include <sched.h>
#include <errno.h>

typedef struct {
    int __dummy;
} posix_spawnattr_t;

typedef struct {
    int __dummy;
} posix_spawn_file_actions_t;

#define POSIX_SPAWN_RESETIDS       0x0001
#define POSIX_SPAWN_SETPGROUP      0x0002
#define POSIX_SPAWN_SETSIGDEF      0x0004
#define POSIX_SPAWN_SETSIGMASK     0x0008
#define POSIX_SPAWN_SETSCHEDPARAM  0x0010
#define POSIX_SPAWN_SETSCHEDULER   0x0020
#define POSIX_SPAWN_USEVFORK       0x0040
#define POSIX_SPAWN_SETSID         0x0080

static inline int posix_spawnattr_init(posix_spawnattr_t *attr) {
    if (attr != NULL)
        attr->__dummy = 0;
    return 0;
}

static inline int posix_spawnattr_destroy(posix_spawnattr_t *attr) {
    (void)attr;
    return 0;
}

static inline int posix_spawnattr_setflags(posix_spawnattr_t *attr, short flags) {
    (void)attr;
    (void)flags;
    return 0;
}

static inline int posix_spawnattr_setsigdefault(posix_spawnattr_t *attr,
                                                const sigset_t *set) {
    (void)attr;
    (void)set;
    return 0;
}

static inline int posix_spawnattr_setsigmask(posix_spawnattr_t *attr,
                                             const sigset_t *set) {
    (void)attr;
    (void)set;
    return 0;
}

static inline int posix_spawn_file_actions_init(
        posix_spawn_file_actions_t *actions) {
    if (actions != NULL)
        actions->__dummy = 0;
    return 0;
}

static inline int posix_spawn_file_actions_destroy(
        posix_spawn_file_actions_t *actions) {
    (void)actions;
    return 0;
}

static inline int posix_spawn_file_actions_addopen(
        posix_spawn_file_actions_t *actions, int fd, const char *path,
        int oflag, mode_t mode) {
    (void)actions;
    (void)fd;
    (void)path;
    (void)oflag;
    (void)mode;
    return 0;
}

static inline int posix_spawn_file_actions_addclose(
        posix_spawn_file_actions_t *actions, int fd) {
    (void)actions;
    (void)fd;
    return 0;
}

static inline int posix_spawn_file_actions_adddup2(
        posix_spawn_file_actions_t *actions, int fd, int new_fd) {
    (void)actions;
    (void)fd;
    (void)new_fd;
    return 0;
}

static inline int posix_spawn(pid_t *pid, const char *path,
                              const posix_spawn_file_actions_t *actions,
                              const posix_spawnattr_t *attr,
                              char *const argv[], char *const envp[]) {
    (void)path;
    (void)actions;
    (void)attr;
    (void)argv;
    (void)envp;
    if (pid != NULL)
        *pid = -1;
    return ENOSYS;
}

#endif /* _SPAWN_H */
