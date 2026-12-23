/* SPDX-License-Identifier: GPL-2.0-only */
#include "firmware.h"
#include <string.h>

static int loadable(const uint8_t *p)
{
    return gk_audio_le32(p) == 1 && gk_audio_le32(p + 20) &&
           (gk_audio_le32(p + 24) & 0x07000000U) != 0x02000000U;
}

int gk_audio_firmware_parse(const uint8_t *image, uint32_t bytes,
                          gk_audio_firmware_s *out)
{
    if (!image || !out || bytes < 52 || bytes > 16U * 1024 * 1024 ||
        memcmp(image, "\177ELF\1\1\1", 7) || gk_audio_le16(image + 18) != 164 ||
        gk_audio_le16(image + 40) != 52 || gk_audio_le16(image + 42) != 32)
        return -1;
    memset(out, 0, sizeof(*out));
    uint32_t phoff = gk_audio_le32(image + 28), count = gk_audio_le16(image + 44);
    if (!count || count > 32 || phoff < 52 || phoff > bytes ||
        count * 32 > bytes - phoff) return -1;
    uint64_t min = 0xffffffffULL, max = 0;
    unsigned hashes = 0, loads = 0;
    for (unsigned i = 0; i < count; i++) {
        const uint8_t *p = image + phoff + i * 32;
        uint32_t off = gk_audio_le32(p + 4), pa = gk_audio_le32(p + 12);
        uint32_t fs = gk_audio_le32(p + 16), ms = gk_audio_le32(p + 20);
        uint32_t flags = gk_audio_le32(p + 24);
        if ((flags & 0x07000000U) == 0x02000000U) {
            if (++hashes != 1 || off > bytes || fs > bytes - off || !fs) return -1;
            out->hash_offset = off; out->hash_bytes = fs;
        }
        if (!loadable(p)) continue;
        if (!(flags & 0x08000000U) || fs > ms || (fs && (off > bytes || fs > bytes - off)) ||
            (uint64_t)pa + ms > 0x100000000ULL) return -1;
        if (pa < min) min = pa;
        if ((uint64_t)pa + ms > max) max = (uint64_t)pa + ms;
        for (unsigned j = 0; j < i; j++) {
            const uint8_t *q = image + phoff + j * 32;
            if (!loadable(q)) continue;
            uint64_t start = gk_audio_le32(q + 12), end = start + gk_audio_le32(q + 20);
            if ((uint64_t)pa < end && start < (uint64_t)pa + ms) return -1;
        }
        loads++;
    }
    if (!hashes || !loads || (min & 4095U) || max <= min ||
        ((max + 4095U) & ~4095ULL) - min > GK_AUDIO_CARVEOUT_BYTES ||
        phoff + count * 32 > GK_AUDIO_METADATA_BYTES ||
        out->hash_bytes > GK_AUDIO_METADATA_BYTES - (phoff + count * 32)) return -1;
    out->min_address = (uint32_t)min;
    out->span = (uint32_t)(((max + 4095U) & ~4095ULL) - min);
    out->header_bytes = phoff + count * 32;
    out->phoff = phoff; out->phnum = count;
    return 0;
}

static int same_info(const uint8_t *image, uint32_t bytes, const gk_audio_firmware_s *info)
{
    gk_audio_firmware_s checked;
    return info && !gk_audio_firmware_parse(image, bytes, &checked) &&
           !memcmp(&checked, info, sizeof(checked));
}

int gk_audio_firmware_metadata(uint8_t *dst, const uint8_t *image,
                             uint32_t bytes, const gk_audio_firmware_s *info)
{
    if (!dst || !same_info(image, bytes, info)) return -1;
    memcpy(dst, image, info->header_bytes);
    memcpy(dst + info->header_bytes, image + info->hash_offset, info->hash_bytes);
    return (int)(info->header_bytes + info->hash_bytes);
}

int gk_audio_firmware_stage(volatile uint8_t *dst, const uint8_t *image,
                          uint32_t bytes, const gk_audio_firmware_s *info)
{
    if (!dst || !same_info(image, bytes, info)) return -1;
    for (unsigned i = 0; i < info->phnum; i++) {
        const uint8_t *p = image + info->phoff + i * 32;
        if (!loadable(p)) continue;
        uint32_t off = gk_audio_le32(p + 4), start = gk_audio_le32(p + 12) - info->min_address;
        uint32_t fs = gk_audio_le32(p + 16), ms = gk_audio_le32(p + 20);
        for (uint32_t j = 0; j < fs; j++) dst[start + j] = image[off + j];
        for (uint32_t j = fs; j < ms; j++) dst[start + j] = 0;
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    return 0;
}
