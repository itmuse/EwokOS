/* SPDX-License-Identifier: GPL-2.0-only */
/* Raw CMD DB inventory. Print even duplicate or non-VRM SMPS names, never
 * use a guessed address to perform an RPMh transaction. */
#define PREFLIGHT_NO_MAIN
#include "preflight.c"

static int smps_list(void)
{
    if (rd(DB + 4) != 0x0c0330dbu) return 1;
    for (unsigned b = 0; b < 8; b++) {
        uintptr_t hdr = DB + 8 + b * 16;
        uint32_t first = rd(hdr);
        if (!(first & 0xffffu)) break;
        unsigned start = 144 + (first >> 16);
        unsigned count = rd(hdr + 4) >> 16;
        if ((start & 3) || start >= DBSZ || count > (DBSZ - start) / 24) return 1;
        printf("bank=%x count=%u\n", first & 0xffffu, count);
        for (unsigned i = 0; i < count; i++) {
            uintptr_t entry = DB + start + 24 * i;
            uint32_t words[2] = {rd(entry), rd(entry + 4)};
            char key[9] = {0};
            memcpy(key, words, 8);
            if (memcmp(key, "smp", 3)) continue;
            for (int j = 0; j < 8; j++)
                if (key[j] && (key[j] < 32 || key[j] > 126)) key[j] = '?';
            printf("%s=%08x raw=%08x/%08x\n", key, rd(entry + 16), words[0], words[1]);
        }
    }
    return 0;
}

#ifndef PREFLIGHT_TEST
int main(int argc, char **argv)
{
    (void)argv;
    if (argc != 1) return 2;
    int rc = probe();
    if (rc != 0 && rc != 4) return rc;
    /* rc=4 can also mean a DB mapping failure. */
    if (!db_mapped) return 4;
    return smps_list();
}
#endif
