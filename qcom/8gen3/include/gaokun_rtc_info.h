#ifndef GAOKUN_EFI_RTC_INFO_H
#define GAOKUN_EFI_RTC_INFO_H

#include <stdint.h>
/* Extension present in bootinfo v1 serial_flags, beyond the UART bits. */
#define GAOKUN_EFI_RTC_PRESENT (1U << 8)
#define GAOKUN_EFI_RTC_MAGIC 0x52544331U
#define GAOKUN_GPS_EPOCH 315964800U

typedef struct {
    uint32_t magic;
    uint32_t unix_offset;
    uint64_t status;
} gaokun_efi_rtc_info_s;

#endif
