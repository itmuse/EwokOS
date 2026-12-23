#ifndef SHIM_SYS_STATFS_H
#define SHIM_SYS_STATFS_H
#include <stdint.h>
struct statfs {
  long f_type; long f_bsize; unsigned long f_blocks; unsigned long f_bfree;
  unsigned long f_bavail; unsigned long f_files; unsigned long f_ffree;
  long f_fsid; long f_namelen; long f_frsize; long f_flags; long f_spare[4];
};
int statfs(const char *path, struct statfs *buf);
int fstatfs(int fd, struct statfs *buf);
#endif
