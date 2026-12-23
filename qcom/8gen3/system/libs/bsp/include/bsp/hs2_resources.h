/* SPDX-License-Identifier: GPL-2.0-only */
#ifndef GAOKUN3_HS2_RESOURCES_H
#define GAOKUN3_HS2_RESOURCES_H
#include <stdint.h>
#include <string.h>
#define HS2_DB_SIZE 0x20000u
/* Same CMD DB layout as system/libs/bsp/src/pcie.c:cmd_db_resource.
 * Require aligned entries, padded names and a unique VRM resource. */
static uint32_t hs2_lookup(uintptr_t base, uint32_t (*rd)(uintptr_t), const char *name)
{
    uint32_t result = 0;
    unsigned found = 0;
    char key[8] = {0};
    size_t len = strlen(name);
    if (!len || len > sizeof key || rd(base + 4) != 0x0c0330dbu) return 0;
    memcpy(key, name, len);
    for (unsigned b = 0; b < 8; b++) {
        uintptr_t hdr = base + 8 + b * 16;
        uint32_t first = rd(hdr);
        if (!(first & 0xffffu)) break;
        unsigned start = 144 + (first >> 16);
        unsigned count = rd(hdr + 4) >> 16;
        if ((start & 3) || start >= HS2_DB_SIZE || count > (HS2_DB_SIZE - start) / 24) return 0;
        for (unsigned i = 0; i < count; i++) {
            uintptr_t entry = base + start + 24 * i;
            uint32_t id[2] = {rd(entry), rd(entry + 4)};
            if (memcmp(key, id, sizeof key)) continue;
            uint32_t addr = rd(entry + 16);
            if ((first & 0xffffu) != 4 || (addr >> 16) != 4 || (addr & 15)) return 0;
            /* Only the exact repeated S12B vote captured on Gaokun3. */
            if (found++ && (found != 2 || strcmp(name, "smpb12") ||
                            addr != 0x40100 || result != addr)) return 0;
            result = addr;
        }
    }
    if (!result) return 0;
    /* Reject a second name referring to a requested address. */
    for (unsigned b = 0; b < 8; b++) {
        uintptr_t hdr = base + 8 + b * 16;
        uint32_t first = rd(hdr);
        if (!(first & 0xffffu)) break;
        unsigned start = 144 + (first >> 16);
        unsigned count = rd(hdr + 4) >> 16;
        if ((start & 3) || start >= HS2_DB_SIZE || count > (HS2_DB_SIZE - start) / 24) return 0;
        for (unsigned i = 0; i < count; i++) {
            uintptr_t entry = base + start + 24 * i;
            if (rd(entry + 16) != result) continue;
            uint32_t id[2] = {rd(entry), rd(entry + 4)};
            if (memcmp(key, id, sizeof key)) return 0;
        }
    }
    return result;
}


static inline int hs2_exact_resources(uintptr_t base, uint32_t (*rd)(uintptr_t))
{
    return hs2_lookup(base, rd, "ldod10") == 0x41200 && hs2_lookup(base, rd, "ldod9") == 0x41100 &&
           hs2_lookup(base, rd, "ldoc8") == 0x42b00 && hs2_lookup(base, rd, "ldod2") == 0x41d00 &&
           hs2_lookup(base, rd, "smpb12") == 0x40100;
}
#endif
