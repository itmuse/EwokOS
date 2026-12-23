/* SPDX-License-Identifier: GPL-2.0-only */
#pragma once
#include <bsp/pcie.h>

static inline int wcn_board_qcnfa765(uint32_t subsystem) {
#if defined(PLATFORM_GAOKUN3) && PLATFORM_GAOKUN3
    /* Gaokun3 shares 17cb:0108 with QCNFA765 but needs the common image. */
    (void)subsystem;
    return 0;
#else
    /* The QCNFA765 nfa765 payload is byte-identical in the linux-firmware
     * hw2.0 and hw2.1 directories (AMSS/M3/regdb/board-2.bin). The endpoint
     * revision is therefore accepted as hw2.0 or hw2.1 while this image tree
     * keeps one canonical hw2.1 copy. The 17cb:0108 form is what replacement
     * cards report; using the generic image makes firmware fall back to a
     * generated MAC instead of exposing the module's calibrated identity. */
    const uint32_t nfa765_qcom =
            ((uint32_t)QCOM8GEN3_PCIE_WLAN_SUBSYS_QCOM_DID << 16) |
            QCOM8GEN3_PCIE_WLAN_SUBSYS_QCOM_VID;
    const uint32_t nfa765_alt =
            ((uint32_t)QCOM8GEN3_PCIE_WLAN_SUBSYS_ALT_DID << 16) |
            QCOM8GEN3_PCIE_WLAN_SUBSYS_ALT_VID;
    return subsystem == nfa765_qcom || subsystem == nfa765_alt;
#endif
}
