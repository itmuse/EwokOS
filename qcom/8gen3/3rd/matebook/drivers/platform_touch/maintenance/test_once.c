/* Host-only fixture. All file operations are relative to a new tempdir. */
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <errno.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <assert.h>
#include <setjmp.h>
typedef struct { int uid; char cmd[256]; } procinfo_t;
static int uid, parent_bad, deny_unlink, fail_flush, flushes, syncs, spawned, waited, fork_result;
static jmp_buf env;
static const char *path(const char *p) {
    assert(p[0] == '/' && p[1] != '/' && !strstr(p, ".."));
    return p + 1;
}
static int proc_info(int pid, procinfo_t *p) {
    (void)pid;
    p->uid = 0;
    strcpy(p->cmd, parent_bad ? "/bin/shell" : "/bin/shell /etc/.init0.rd.no-pcied");
    return 0;
}
static int mock_stat(const char *p, struct stat *st) {
    int r = stat(path(p), st);
    st->st_uid = !strcmp(p, "/bin/shell") ? 501 : 0;
    st->st_gid = 0;
    return r;
}
static int mock_fstat(int fd, struct stat *st) {
    int r = fstat(fd, st);
    st->st_uid = 0;
    return r;
}
static int mock_fork(void) {
    assert(flushes == 2 && syncs == 1 && access("etc/init0.rd", F_OK) == -1);
    spawned++;
    return fork_result;
}
static int ewok_waitpid(int pid) {
    assert(pid == 18);
    waited++;
    return -1;
}
static void proc_block(void) { longjmp(env, 1); }
static void proc_exec(const char *cmd) {
#ifdef GK_TRIAL2
    assert(!strcmp(cmd, "/bin/shell /etc/gk_trial2.rd"));
#elif defined(GK_TRIAL)
    assert(!strcmp(cmd, "/bin/shell /etc/gk_trial.rd"));
#else
    assert(!strcmp(cmd, "/bin/shell /etc/gk_ssh.rd"));
#endif
    longjmp(env, 2);
}
#define GK_TEST
#define main run
#define stat(p,s) mock_stat(p,s)
#define fstat(f,s) mock_fstat(f,s)
#define open(p,f) open(path(p),f)
#define unlink(p) (deny_unlink ? -1 : unlink(path(p)))
#define getuid() uid
#define getgid() uid
#define sync() ((void)syncs++)
#define fsync(fd) (++flushes == fail_flush ? -1 : fsync(fd))
#define fork() mock_fork()
#define klog(fmt, code) ((void)(code))
#include "gk_once.c"
#undef main
#undef unlink
#undef open

static void put(const char *p, const char *text, int mode) {
    int fd = open(path(p), O_CREAT|O_TRUNC|O_WRONLY, mode);
    assert(fd >= 0 && !fchmod(fd, mode));
    assert(write(fd, text, strlen(text)) == (ssize_t)strlen(text));
    assert(!close(fd));
}
static void prepare(void) {
    spawned = waited = flushes = syncs = fail_flush = uid = parent_bad = deny_unlink = 0;
    fork_result = 18;
#ifdef GK_TRIAL
    put(DRIVER, "touch", 0700);
#endif
    put(SELF, "bin", 0700);
    put(SHELL, "shell", 0755);
    assert(!truncate(path(SHELL), 204608));
    put(COPY, ARMED, 0644);
    put(ENTRY, ARMED, 0600);
    put(PROFILE, profile, 0600);
    put("/dev/pcie0", "pcie", 0600);
}
static int attempt(void) {
    char *args[] = {SELF, NULL};
    int j = setjmp(env);
    if (j) return j;
    assert(run(1, args) == 1);
    return 0;
}
int main(void) {
#ifdef GK_TRIAL2
    int fd = open("maintenance/trial2_init0.rd", O_RDONLY);
    assert(checked(fd, ARMED) && !close(fd));
    fd = open("maintenance/gk_trial2.rd", O_RDONLY);
#elif defined(GK_TRIAL)
    int fd = open("maintenance/trial_init0.rd", O_RDONLY);
    assert(checked(fd, ARMED) && !close(fd));
    fd = open("maintenance/gk_trial.rd", O_RDONLY);
#else
    int fd = open("maintenance/init0.rd", O_RDONLY);
    assert(checked(fd, ARMED) && !close(fd));
    fd = open("maintenance/gk_ssh.rd", O_RDONLY);
#endif
    assert(checked(fd, profile) && !close(fd));
    char temp[] = "/tmp/gk-once-XXXXXX";
    assert(mkdtemp(temp) && !chdir(temp));
    assert(!mkdir("etc",0700) && !mkdir("bin",0700) && !mkdir("sbin",0700) && !mkdir("dev",0700));
#ifdef GK_TRIAL
    assert(!mkdir("drivers",0700) && !mkdir("drivers/matebook",0700));
    prepare(); put("/dev/bt0","busy",0600); assert(!attempt() && !spawned);
    assert(!unlink("dev/bt0"));
    prepare(); put(DRIVER,"touch",0777); assert(!attempt() && !spawned);
    prepare(); assert(!unlink(path(DRIVER))); assert(!attempt() && !spawned);
    put("/etc/init.rd", "original", 0600);
#endif
    prepare(); uid = 1; assert(!attempt() && !spawned && !flushes);
    prepare(); parent_bad = 1; assert(!attempt() && !spawned);
    prepare(); put(COPY, "other\n",0644); assert(!attempt() && !spawned);
    prepare(); put(ENTRY, ARMED,0666); assert(!attempt() && !spawned);
    prepare(); put(SELF, "bin",0777); assert(!attempt() && !spawned);
    prepare(); put(PROFILE, profile,0666); assert(!attempt() && !spawned);
    prepare(); put(PROFILE, "other",0600); assert(!attempt() && !spawned);
    prepare(); fail_flush = 1; assert(!attempt() && !spawned);
    prepare(); fail_flush = 2; assert(!attempt() && !spawned);
    prepare(); deny_unlink = 1; assert(!attempt() && !spawned);
    assert(!attempt() && !spawned);
    prepare(); assert(!unlink("dev/pcie0")); assert(!attempt() && !spawned);
    prepare(); put("/dev/touch0", "busy",0600); assert(!attempt() && !spawned);
    assert(!unlink("dev/touch0"));
    prepare(); put(SHELL, "changed",0755); assert(!attempt() && !spawned);
    prepare(); assert(!chmod(path(SHELL),0775)); assert(!attempt() && !spawned);
    prepare(); fork_result = -1; assert(!attempt() && spawned && !waited);
    prepare(); fork_result = 0; assert(attempt() == 2 && spawned == 1);
    prepare(); assert(attempt() == 1 && waited == 1 && spawned == 1);
    assert(!attempt() && spawned == 1 && absent(ENTRY));
#ifdef GK_TRIAL
    fd = open("etc/init.rd", O_RDONLY);
    assert(checked(fd, "original") && !close(fd) && !unlink("etc/init.rd"));
    assert(!unlink(path(DRIVER)) && !rmdir("drivers/matebook") && !rmdir("drivers"));
#endif
    assert(!unlink(path(COPY)) && !unlink(path(PROFILE)) && !unlink(path(SELF)) &&
           !unlink(path(SHELL)) && !unlink("dev/pcie0"));
    assert(!rmdir("etc") && !rmdir("dev") && !rmdir("bin") && !rmdir("sbin"));
    assert(!chdir("/") && !rmdir(temp));
    puts(SELF " host checks passed");
    return 0;
}
