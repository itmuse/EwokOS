/* One-shot, foreground-only profile for a root, early-PCIe USB boot.
 * Not installed by the normal build. Never edit the regular desktop profile. */
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <errno.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#ifndef GK_TEST
#include <ewoksys/proc.h>
#include <ewoksys/wait.h>
#include <ewoksys/klog.h>
#endif

#ifdef GK_TRIAL2
#define GK_TRIAL
#define SELF "/sbin/gk_trial2"
#define PROFILE "/etc/gk_trial2.rd"
#define DRIVER "/drivers/matebook/touch5"
#define CONTENT "gk_trial2_profile.inc"
#elif defined(GK_TRIAL)
#define SELF "/sbin/gk_trial"
#define PROFILE "/etc/gk_trial.rd"
#define DRIVER "/drivers/matebook/touch4"
#define CONTENT "gk_trial_profile.inc"
#else
#define SELF "/sbin/gk_once"
#define CONTENT "gk_profile.inc"
#define PROFILE "/etc/gk_ssh.rd"
#endif
#define ENTRY "/etc/init0.rd"
#define COPY "/etc/.init0.rd.no-pcied"
#define SHELL "/bin/shell"
#define ARMED "@" SELF "\n"
static const char profile[] =
#include CONTENT
;

static int trusted(const struct stat *st) {
    return S_ISREG(st->st_mode) && st->st_uid == 0 &&
           !(st->st_mode & 06022) && st->st_size > 0;
}

static int checked(int fd, const char *content) {
    char buf[sizeof(profile)];
    struct stat st;
    size_t n = strlen(content);
    return fd >= 0 && n < sizeof(buf) && !fstat(fd, &st) && trusted(&st) &&
           st.st_size == (off_t)n && read(fd, buf, n) == (ssize_t)n &&
           !memcmp(buf, content, n);
}

static int absent(const char *name) {
    struct stat st;
    errno = 0;
    return stat(name, &st) < 0 && errno == ENOENT;
}

static int boot_identity(void) {
    procinfo_t parent;
    struct stat st;
    if (getuid() != 0 || getgid() != 0 || proc_info(getppid(), &parent) ||
        parent.uid != 0) return 0;
    parent.cmd[sizeof(parent.cmd)-1] = 0;
    if (strcmp(parent.cmd, SHELL " " COPY)) return 0;
    if (stat(SELF, &st) || !trusted(&st) || !(st.st_mode & 0100)) return 0;
    int fd = open(COPY, O_RDONLY);
    if (fd < 0) return 0;
    int ok = checked(fd, ARMED);
    return !close(fd) && ok;
}

/* Disable before unlink. The shell reads the filtered copy, never this fd.
 * On EwokOS sync() alone only requests asynchronous per-open-fd flushes.
 * fsync also commits ext3 and waits for the underlying USB flush. */
static int consume(void) {
    int fd = open(ENTRY, O_RDWR);
    if (fd < 0) return 0;
    int ok = checked(fd, ARMED) && !lseek(fd, 0, SEEK_SET) &&
             write(fd, "#", 1) == 1 && !fsync(fd);
    if (close(fd) || !ok) return 0;
    fd = open(ENTRY, O_RDONLY);
    if (fd < 0) return 0;
    ok = checked(fd, "#" SELF "\n");
    if (close(fd) || !ok || unlink(ENTRY)) return 0;
    fd = open(PROFILE, O_RDONLY);
    if (fd < 0) return 0;
    sync();
    ok = !fsync(fd) && absent(ENTRY) && checked(fd, profile);
    return !close(fd) && ok;
}

static int ready(void) {
    struct stat st;
#ifdef GK_TRIAL
    /* QUP0 SE2 can share the wrapper only in the audited FIFO-only
     * Bluetooth build. Verify the installed btd against that image before
     * arming. Never attach an existing desktop or a second BT owner. */
    if (!absent("/dev/bt0") || stat(DRIVER, &st) || !trusted(&st) ||
        !(st.st_mode & 0100)) return 0;
#endif
    /* Stock image shell is packaged by uid 501. Its binary must also
     * be compared with the known image before staging the profile. */
    return !stat(SHELL, &st) && S_ISREG(st.st_mode) && st.st_uid == 501 &&
           st.st_gid == 0 && (st.st_mode & 07777) == 0755 && st.st_size == 204608 &&
           !stat("/dev/pcie0", &st) && absent("/dev/touch0") &&
           absent("/dev/x") && absent("/dev/net0") && absent("/dev/wl0");
}

int main(int argc, char **argv) {
    if (argc != 1 || strcmp(argv[0], SELF) || !boot_identity() ||
        !consume() || !ready()) return 1;
    int pid = fork();
    if (pid < 0) return 1;
    if (!pid) {
        proc_exec(SHELL " " PROFILE);
        _exit(1);
    }
    /* Even a failed profile may have detached drivers already. Never let
     * init start a second set in the same boot. Reboot now runs init.rd. */
    int result = ewok_waitpid(pid);
    klog(SELF ": one-shot profile exited %d, holding until reboot\n", result);
    for (;;) proc_block();
}
