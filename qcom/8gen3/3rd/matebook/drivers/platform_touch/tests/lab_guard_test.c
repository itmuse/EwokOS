#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#define Q8B_LAB_TEST
typedef struct { int pid; char cmd[256]; } procinfo_t;
typedef uintptr_t ewokos_addr_t;
enum { SYS_GET_PROCS_NUM, SYS_GET_PROCS };
static const char *entry, *other;
static int uid, seen, truncated, hidden, race, scans;
static int getuid(void) { return uid; }
static int getpid(void) { return 100; }
static int syscall0(int op) { assert(op == SYS_GET_PROCS_NUM); return other ? 2 : 0; }
static int syscall2(int op, unsigned count, uintptr_t data) {
    assert(op == SYS_GET_PROCS && count >= 2 && other);
    procinfo_t *p = (void *)data;
    p[0].pid = hidden ? 99 : 100;
    strcpy(p[0].cmd, "touch_dma_lab irq --exclusive");
    p[1].pid = 101;
    strcpy(p[1].cmd, other);
    return truncated ? 1 : 2;
}
typedef int DIR;
struct dirent { char d_name[256]; };
static DIR *opendir(const char *path) {
    assert(!strcmp(path,"/dev"));
    if (race && ++scans == 2) entry = race == 1 ? "touch0" : "bt3";
    seen = 0;
    return entry ? &seen : NULL;
}
static struct dirent *readdir(DIR *d) {
    static struct dirent de;
    assert(d == &seen);
    if (seen++ || !*entry) return NULL;
    strcpy(de.d_name,entry);
    return &de;
}
static int closedir(DIR *d) { assert(d == &seen); return 0; }
static const char *profile;
static int mount_owner = 100;
static int dev_get_pid(const char *path) {
    assert(!strcmp(path,"/dev/touch0"));
    return mount_owner;
}
static const char *maintenance_env(const char *name) {
    assert(!strcmp(name,"GK_TOUCH_MAINTENANCE"));
    return profile;
}
#define getenv maintenance_env
#include "../lab_guard.c"
int main(void) {
    entry = "log";
    other = "shell";
    uid = 1;
    assert(lab_guard_check());
    uid = 0;
    assert(!lab_guard_check());
    const char *nodes[] = {NULL,"","x","touch0","touch","bt0"};
    for (unsigned i=0;i<sizeof(nodes)/sizeof(*nodes);i++) {
        entry=nodes[i];
        assert(lab_guard_check());
    }
    entry = "log";
    const char *owners[] = {NULL, "/drivers/matebook/touch2 /dev/touch0 --dma-identity",
        "/drivers/matebook/touch3", "platform_touch", "himaxd", "/dev/touch0", "touch_dma_lab", "xserverd", "btd", "/dev/bt0",
        "/tmp/exclusive irq --exclusive", "/bin/sudo /drivers/touch2", "nosudo touch_dma_lab"};
    for (unsigned i=0;i<sizeof(owners)/sizeof(*owners);i++) {
        other=owners[i];
        assert(lab_guard_check());
    }
    other = "shell";
    other = "/bin/sudo /tmp/touch_dma_lab_exclusive irq --exclusive";
    assert(!lab_guard_check());
    other = "shell";
    truncated = 1;
    assert(lab_guard_check());
    truncated = 0;
    hidden = 1;
    assert(lab_guard_check());
    hidden = 0;
    race = 1;
    assert(lab_guard_check() && scans == 2);
    race = 0;
    assert(lab_driver_guard());
    profile = "0";
    assert(lab_driver_guard());
    profile = "1";
    assert(!lab_driver_guard());
    mount_owner = 101;
    assert(lab_driver_guard());
    mount_owner = 100;
    entry = "disp0";
    other = "/bin/sudo /bin/devcmd /dev/touch0 start-dma 32";
    assert(!lab_driver_guard());
    const char *blocked[] = {"x","bt0","bt1","bt_hci","touch",NULL};
    for (unsigned i=0;i<sizeof(blocked)/sizeof(*blocked);i++) {
        entry = blocked[i];
        assert(lab_driver_guard());
    }
    entry = "touch0";
    for (unsigned i=0;i<sizeof(owners)/sizeof(*owners);i++) {
        other=owners[i];
        assert(lab_driver_guard());
    }
    other = "shell";
    scans = 0;
    race = 2;
    assert(lab_driver_guard() && scans == 2);
    puts("Lab owner guard passed");
    return 0;
}
