#include <assert.h>
#include <string.h>
#include "../../../../../efi/rtc_capture.h"

static UINTN size = 12;
static EFI_STATUS status;
static EFI_STATUS get_variable(CHAR16 *name, EFI_GUID *guid, uint32_t *attrs,
                               UINTN *bytes, void *data)
{
    CHAR16 expected[] = {'R', 'T', 'C', 'I', 'n', 'f', 'o', 0};
    assert(!memcmp(name, expected, sizeof(expected)));
    assert(guid->Data1 == 0x882f8c2b && !attrs && *bytes == 12);
    *bytes = size;
    *(uint32_t *)data = 1234;
    return status;
}

int main(void)
{
    rtc_runtime_services_s rt = {.get_variable = get_variable};
    EFI_SYSTEM_TABLE st = {.RuntimeServices = &rt};
    gaokun_efi_rtc_info_s info;
    gaokun_efi_capture_rtc_offset(&st, &info);
    assert(info.magic == GAOKUN_EFI_RTC_MAGIC);
    assert(info.unix_offset == GAOKUN_GPS_EPOCH + 1234);
    size = 4;
    gaokun_efi_capture_rtc_offset(&st, &info);
    assert(!info.magic);
    size = 12;
    status = EFI_NOT_FOUND;
    gaokun_efi_capture_rtc_offset(&st, &info);
    assert(!info.magic && info.status == EFI_NOT_FOUND);
    st.RuntimeServices = NULL;
    gaokun_efi_capture_rtc_offset(&st, &info);
    assert(!info.magic);
    return 0;
}
