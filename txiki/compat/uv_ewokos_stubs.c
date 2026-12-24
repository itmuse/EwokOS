#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <dirent.h>
#include <pwd.h>
#include <grp.h>
#include <sys/types.h>
#include <dlfcn.h>
#include <ifaddrs.h>
#include <sys/socket.h>
#include <netinet/in.h>
int pthread_atfork(void (*p)(void), void (*q)(void), void (*r)(void)) { (void)p;(void)q;(void)r; return 0; }
int pthread_getname_np(pthread_t t, char *n, size_t l) { (void)t;(void)n;(void)l; return ENOSYS; }
int pthread_setname_np(pthread_t t, const char *n) { (void)t;(void)n; return ENOSYS; }
int pthread_getschedparam(pthread_t t, int *pol, struct sched_param *par) { (void)t;(void)par; if(pol)*pol=0; return 0; }
int pthread_setschedparam(pthread_t t, int pol, const struct sched_param *par) { (void)t;(void)pol;(void)par; return 0; }
/* EwokOS has no NSS: parse the flat files directly.  Returning res == NULL
 * makes libuv's uv_os_homedir() fail when HOME is unset, which leaves txiki
 * without a home directory in graphical sessions; these lookups must work. */
static int copy_passwd_field(char **p, size_t *left, char **out, const char *src) {
    size_t n = strlen(src) + 1;
    if (n > *left) {
        return -1;
    }
    memcpy(*p, src, n);
    *out = *p;
    *p += n;
    *left -= n;
    return 0;
}

int getpwuid_r(uid_t uid, struct passwd *pwd, char *buf, size_t len, struct passwd **res) {
    if (!pwd || !res) {
        return EINVAL;
    }
    *res = NULL;

    FILE *f = fopen("/etc/passwd", "r");
    if (f != NULL) {
        char line[512];
        while (fgets(line, sizeof(line), f) != NULL) {
            char name[128], home[256], shell[128];
            int id;
            unsigned int gid;
            if (sscanf(line, "%127[^:]:%*[^:]:%d:%u:%255[^:]:%127[^:]",
                       name, &id, &gid, home, shell) != 5 || (uid_t) id != uid) {
                continue;
            }
            fclose(f);
            char *p = buf;
            size_t left = len;
            if (copy_passwd_field(&p, &left, &pwd->pw_name, name) ||
                copy_passwd_field(&p, &left, &pwd->pw_dir, home) ||
                copy_passwd_field(&p, &left, &pwd->pw_shell, shell)) {
                return ERANGE;
            }
            pwd->pw_passwd = (char *) "x";
            pwd->pw_gecos = (char *) "";
            pwd->pw_uid = (uid_t) id;
            pwd->pw_gid = (gid_t) gid;
            *res = pwd;
            return 0;
        }
        fclose(f);
    }

    /* Minimal fallback for the built-in accounts if /etc/passwd is missing. */
    static const struct { uid_t uid; const char *name, *home; } users[] = {
        { 0, "root", "/home/root" }, { 1, "sys", "/home/sys" },
        { 100, "misa", "/home/misa" }, { 1000, "guest", "/tmp/home/guest" },
    };
    for (size_t i = 0; i < sizeof(users) / sizeof(users[0]); i++) {
        if (users[i].uid != uid) {
            continue;
        }
        char *p = buf;
        size_t left = len;
        if (copy_passwd_field(&p, &left, &pwd->pw_name, users[i].name) ||
            copy_passwd_field(&p, &left, &pwd->pw_dir, users[i].home) ||
            copy_passwd_field(&p, &left, &pwd->pw_shell, "/bin/shell")) {
            return ERANGE;
        }
        pwd->pw_passwd = (char *) "x";
        pwd->pw_gecos = (char *) "";
        pwd->pw_uid = uid;
        pwd->pw_gid = uid;
        *res = pwd;
        return 0;
    }
    return 0;
}

int getgrgid_r(gid_t gid, struct group *grp, char *buf, size_t len, struct group **res) {
    if (!grp || !res) {
        return EINVAL;
    }
    *res = NULL;

    FILE *f = fopen("/etc/group", "r");
    if (f == NULL) {
        return 0;
    }
    char line[512];
    while (fgets(line, sizeof(line), f) != NULL) {
        char name[128];
        int id;
        if (sscanf(line, "%127[^:]:%*[^:]:%d:", name, &id) != 2 || (gid_t) id != gid) {
            continue;
        }
        fclose(f);
        if (strlen(name) + 1 > len) {
            return ERANGE;
        }
        strcpy(buf, name);
        grp->gr_name = buf;
        grp->gr_passwd = (char *) "x";
        grp->gr_gid = (gid_t) id;
        grp->gr_mem = NULL;
        *res = grp;
        return 0;
    }
    fclose(f);
    return 0;
}
char *ptsname(int fd) { (void)fd; return NULL; }
int scandir(const char *d, struct dirent ***nl, int (*f)(const struct dirent *), int (*c)(const struct dirent **, const struct dirent **)) { (void)d;(void)nl;(void)f;(void)c; errno=ENOSYS; return -1; }
int futimens(int fd, const struct timespec t[2]) { (void)fd;(void)t; errno=ENOSYS; return -1; }
int fchown(int fd, uid_t u, gid_t g) { (void)fd;(void)u;(void)g; errno=ENOSYS; return -1; }
int lchown(const char *p, uid_t u, gid_t g) { (void)p;(void)u;(void)g; errno=ENOSYS; return -1; }
struct statfs;
int statfs(const char *p, struct statfs *b) { (void)p;(void)b; errno=ENOSYS; return -1; }
int fstatfs(int fd, struct statfs *b) { (void)fd;(void)b; errno=ENOSYS; return -1; }

void *dlsym(void *handle, const char *symbol) { (void)handle; (void)symbol; return NULL; }
char *dlerror(void) { return NULL; }

int getifaddrs(struct ifaddrs **ifap) { if (ifap) *ifap = NULL; errno = ENOSYS; return -1; }
void freeifaddrs(struct ifaddrs *ifa) { (void)ifa; }

/*
 * C++ runtime glue for the Ada URL parser.  ada.cpp is built against the
 * toolchain's libstdc++ (EWOK_STL is C++14), whose string/exception support
 * pulls in a few libc and C++ ABI entry points EwokOS does not provide.
 */
void *__dso_handle __attribute__((visibility("hidden"))) = &__dso_handle;

int __cxa_atexit(void (*func)(void *), void *arg, void *dso_handle) {
    (void)func;
    (void)arg;
    (void)dso_handle;
    return 0;
}

int __xpg_strerror_r(int errnum, char *buf, size_t buflen) {
    const char *msg = strerror(errnum);
    size_t n;

    if (msg == NULL)
        msg = "Unknown error";
    n = strlen(msg);
    if (buflen > 0) {
        if (n >= buflen)
            n = buflen - 1;
        memcpy(buf, msg, n);
        buf[n] = '\0';
    }
    return 0;
}

/* Referenced by libstdc++'s verbose terminate handler, which newlib binds to
 * its reentrancy structure.  The handler is only reached on an uncaught C++
 * exception, which cannot happen in this build (-fno-exceptions). */
void *_impure_ptr = 0;
