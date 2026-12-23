/* SPDX-License-Identifier: GPL-2.0-only */
/* Compare gaokun-snd's scatter loader with the BSP on ordinary host RAM. */
#include "firmware.h"
#include <qcom8gen3_mdt_load.h>
#include <stdio.h>
#include <string.h>

static uint8_t image[16 * 1024 * 1024], metadata[GK_AUDIO_METADATA_BYTES];
static uint8_t reference[GK_AUDIO_CARVEOUT_BYTES], staged[GK_AUDIO_CARVEOUT_BYTES];

int main(int argc, char **argv)
{
    FILE *f = argc == 2 ? fopen(argv[1], "rb") : NULL;
    if (!f) return 1;
    size_t size = fread(image, 1, sizeof(image), f);
    int complete = feof(f) && !ferror(f);
    fclose(f);
    gk_audio_firmware_s info;
    if (!complete || gk_audio_firmware_parse(image, size, &info) ||
        info.phnum != 22 || info.span != sizeof(staged) ||
        gk_audio_firmware_metadata(metadata, image, size, &info) != 8228)
        return 1;

    qcom8gen3_mdt_phdr segments[32];
    memcpy(segments, image + info.phoff, info.phnum * sizeof(*segments));
    memset(staged, 0xa5, sizeof(staged));
    memset(reference, 0xa5, sizeof(reference));
    if (gk_audio_firmware_stage(reference, image, size, &info) ||
        qcom8gen3_mdt_stage(staged, sizeof(staged), image, size,
                            segments, info.phnum, info.min_address) ||
        memcmp(staged, reference, sizeof(staged)))
        return 1;

    /* A BSS-only segment may point past EOF. A nonempty one may not. */
    qcom8gen3_mdt_phdr *last = &segments[info.phnum - 1];
    if (last->p_filesz || last->p_offset <= size || !last->p_memsz) return 1;
    last->p_filesz = 1;
    memcpy(image + info.phoff, segments, info.phnum * sizeof(*segments));
    if (!qcom8gen3_mdt_validate_loads(size, segments, info.phnum,
                                      info.min_address, sizeof(staged)) ||
        !gk_audio_firmware_parse(image, size, &info))
        return 1;
    puts("Gaokun3 ADSP layout, BSP staging and invalid range checks passed");
    return 0;
}
