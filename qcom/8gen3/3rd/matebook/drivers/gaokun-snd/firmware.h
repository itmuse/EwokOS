/* SPDX-License-Identifier: GPL-2.0-only */
#ifndef GAOKUN_AUDIO_FIRMWARE_H
#define GAOKUN_AUDIO_FIRMWARE_H
#include "protocol.h"
#define GK_AUDIO_CARVEOUT 0x86c00000ULL
#define GK_AUDIO_CARVEOUT_BYTES 0x02000000U
#define GK_AUDIO_METADATA_BYTES 0x4000U
typedef struct {
    uint32_t min_address, span, header_bytes, hash_offset, hash_bytes;
    uint32_t phoff, phnum;
} gk_audio_firmware_s;
int gk_audio_firmware_parse(const uint8_t *image, uint32_t bytes,
                          gk_audio_firmware_s *out);
int gk_audio_firmware_stage(volatile uint8_t *dst, const uint8_t *image,
                          uint32_t bytes, const gk_audio_firmware_s *info);
int gk_audio_firmware_metadata(uint8_t *dst, const uint8_t *image,
                             uint32_t bytes, const gk_audio_firmware_s *info);
#endif
