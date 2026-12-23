/* SPDX-License-Identifier: GPL-2.0-only */
/* Synchronous one-shot after switchroot. usbhostd remains sole xHCI owner.
 * No RPMh/SPMI transactions. Restrict the previously validated handoff to
 * the exact Gaokun3 USB deployment; resource names alone do not prove power. */
#ifndef BOOT_TEST
#define HS2_BOOT
#include "init.c"
#include <stdlib.h>
#include <ewoksys/klog.h>
#include <ewoksys/vdevice.h>
#include <qcom8gen3_platform.h>
#endif

static int enabled(const char *buf, size_t len)
{
    static const char gate[] = "gaokun3-hs2-v1\n";
    return len == sizeof gate - 1 && !memcmp(buf, gate, len);
}

static int board(const char *machine, unsigned width, unsigned height)
{
    /* This UEFI provides no model. Never trust the fallback by itself. */
    return !strcmp(machine, "radxa-dragon-qcom8gen3") &&
           width == 1600 && height == 2560;
}

/* Check the established owner before MMIO. Reject any history of
 * attachment or a pending change on this controller, even if now idle. */
static int owner_idle(const char *reply)
{
    if (!reply || !strstr(reply, "\nmp=ready usb2_susphy=f->0 skip=0 source=marker\n"))
        return 0;
    const char *line = strstr(reply, "\nhc0 usb2-mp mapped=1 present=1 failed=0 ports=6\n");
    if (!line) return 0;
    line = strchr(line + 1, '\n');
    for (unsigned p = 1; p <= 6; p++) {
        char expected_line[240];
        int len = snprintf(expected_line, sizeof expected_line,
            "\nroot=%u hc=0 port=%u PORTSC=000002a0 ccs=0 pp=1 ped=0 pls=5 speed=0 csc=0 oc=0"
            " boot=000002a0 psc=0 acks=0 up=0 down=0 seen_ccs=0 seen=00000000 change=00000000",
            p, p);
        if (!line || len < 1 || (size_t)len >= sizeof expected_line ||
            strncmp(line, expected_line, len) || line[len] != '\n') return 0;
        line += len;
    }
    return 1;
}

static int reset_enabled(const char *buf, size_t len)
{
    static const char key[] = "gaokun3-hs2-reset-v1\n";
    return len == sizeof key - 1 && !memcmp(buf, key, len);
}

static int owner_mode(const char *reply)
{
    if (!owner_idle(reply)) return 0;
    if (!strstr(reply, "\nhs2-reset=")) return 1;
    return strstr(reply, "\nhs2-reset=pending bcr=0 step=0 writes=0 release=0\n") ? 2 : 0;
}

#ifndef BOOT_TEST
static int gate(void)
{
    char buf[32];
    FILE *f = fopen("/etc/gaokun3-hs2-reset", "r");
    if (f) {
        size_t n = fread(buf, 1, sizeof buf, f);
        fclose(f);
        if (!reset_enabled(buf, n)) return 0;
        f = fopen("/etc/gaokun3-hs2", "r");
        if (!f) return 2;
        fclose(f);
        return 0;
    }
    f = fopen("/etc/gaokun3-hs2", "r");
    if (!f) return 0;
    size_t n = fread(buf, 1, sizeof buf, f);
    fclose(f);
    return enabled(buf, n);
}

static int gaokun(void)
{
    sys_info_t info;
    qcom8gen3_platform_data_t pd;
    if (sys_get_sys_info(&info) || !board_page()) return 0;
    info.machine[sizeof info.machine - 1] = 0;
    memcpy(&pd, info.platform_data, sizeof pd);
    return board(info.machine, pd.fb.width, pd.fb.height);
}

static int usb_ready(void)
{
    char *reply = dev_cmd("/dev/usb0", "ports");
    int ready = owner_mode(reply);
    free(reply);
    return ready;
}

static int request_reset(void)
{
    char *reply = dev_cmd("/dev/usb0", "hs2-init");
    if (!reply) return 16;
    printf("%s", reply);
    int ok = !strncmp(reply, "hs2-reset=ok ", 13);
    free(reply);
    return ok ? 0 : 16;
}
#endif

static int boot_check(int argc, char **argv)
{
    if (argc != 1 && (argc != 2 || strcmp(argv[1], "--boot"))) return 10;
    if (getuid() != 0) return 11;
    int mode = gate();
    if (!mode) return 12;
    if (!gaokun()) return 13;
    if (usb_ready() != mode) return 14;
    int rc = probe();
    if (rc) return rc;
    if (!exact_resources()) return 4;
    if (!still_idle()) return 5;
    unsigned page = board_page();
    if (page != 4096 && page != 16384 && page != 65536) return 1;
    if (argc == 1) return 0;
    if (gate() != mode || usb_ready() != mode) return 15;
    if (mode == 2) return request_reset();
    return initialize(page);
}

#ifndef BOOT_TEST
int main(int argc, char **argv)
{
    static const char *reason[] = {
        "ok", "board", "clock", "controller", "resource", "layout",
        "handoff", "write", "release", "readback", "arguments", "uid",
        "disabled", "machine", "owner-or-connected", "changed", "reset-failed"
    };
    int rc = boot_check(argc, argv);
    const char *action = argc == 1 ? "check" : "boot";
    slog("hs2-boot: %s %s (%d)\n", action, reason[rc], rc);
    printf("hs2-boot: %s %s (%d)\n", action, reason[rc], rc);
    return rc;
}
#endif
