#ifndef Q8B_SMMU_H
#define Q8B_SMMU_H
#include <stdint.h>
#ifdef Q8B_LAB
int q8b_lab_snapshot(void);
int q8b_lab_tables(void);
#ifdef Q8B_LAB_OFFLINE
/* 1: inactive stream, bank only; 2: add S2CR; 3: publish SMR. Always detach. */
int q8b_lab_route(unsigned stage);
#endif
#endif
#if !defined(Q8B_LAB) || defined(Q8B_LAB_OFFLINE)
/* Single SE6 owner at boot. RX follows TX by 8192 bytes in both spaces.
 * A -2 result quarantines all resources until hardware reset. */
int q8b_smmu_map(uintptr_t *pool_va, uint32_t *iova);
/* Only before submitting work, or with hardware independently quiesced. */
int q8b_smmu_unmap(void);
int q8b_smmu_valid(void);
int q8b_smmu_status(char *buf, unsigned size);
#endif
#endif
