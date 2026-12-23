#ifndef GAOKUN_EFI_RTC_CAPTURE_H
#define GAOKUN_EFI_RTC_CAPTURE_H
#include "efi.h"
#include "../include/gaokun_rtc_info.h"

typedef struct {
	uint64_t header[3];
	void *time_and_virtual_services[6];
	EFI_STATUS (*get_variable)(uint16_t *, EFI_GUID *, uint32_t *,
				   UINTN *, void *);
} rtc_runtime_services_s;

/* Qualcomm stores the epoch correction in RTCInfo on Windows systems.
 * Capture it before ExitBootServices; EL0 drivers cannot call EFI runtime.
 * Layout and GPS conversion follow Linux rtc-pm8xxx.c. */
static inline void gaokun_efi_capture_rtc_offset(EFI_SYSTEM_TABLE *st,
		gaokun_efi_rtc_info_s *info)
{
	static EFI_GUID guid = { 0x882f8c2b, 0x9646, 0x435f,
		{0x8d, 0xe5, 0xf2, 0x08, 0xff, 0x80, 0xc1, 0xbd} };
	uint16_t name[] = {'R', 'T', 'C', 'I', 'n', 'f', 'o', 0};
	struct { uint32_t offset_gps; uint8_t reserved[8]; } variable = {0};
	UINTN size = sizeof(variable);
	rtc_runtime_services_s *rt = st->RuntimeServices;
	info->magic = 0;
	info->unix_offset = 0;
	info->status = EFI_ERROR_BIT | 3U;
	if (rt && rt->get_variable) {
		info->status = rt->get_variable(name, &guid, 0, &size, &variable);
		if (info->status == EFI_SUCCESS && size == sizeof(variable)) {
			info->unix_offset = variable.offset_gps + GAOKUN_GPS_EPOCH;
			info->magic = GAOKUN_EFI_RTC_MAGIC;
		}
	}
}

#endif
