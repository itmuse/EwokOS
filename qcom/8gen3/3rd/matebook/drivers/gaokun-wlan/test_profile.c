/* SPDX-License-Identifier: GPL-2.0-only */
#include <assert.h>
#include "wcn_profile.h"

int main(void)
{
    qcom8gen3_pcie_device_t radio = {
        .controller = QCOM8GEN3_PCIE4, .vendor_id = 0x17cb, .device_id = 0x1103,
        .subsystem_vendor = 0x17cb, .subsystem_device = 0x0108
    };
    assert(qcom8gen3_pcie_is_wlan(&radio));
    assert(wcn_board_qcnfa765(0x010817cb) == !PLATFORM_GAOKUN3);
    assert(wcn_board_qcnfa765(0xe130105b) == !PLATFORM_GAOKUN3);
    assert(!wcn_board_qcnfa765(0x12345678));
    radio.subsystem_vendor = 0x5678;
    assert(qcom8gen3_pcie_is_wlan(&radio) == PLATFORM_GAOKUN3);
    radio.device_id++;
    assert(!qcom8gen3_pcie_is_wlan(&radio));
    radio.device_id--;
    radio.controller = QCOM8GEN3_PCIE3A;
    assert(!qcom8gen3_pcie_is_wlan(&radio));
    return 0;
}
