#ifndef GAOKUN_Q8B_PLATFORM_H
#define GAOKUN_Q8B_PLATFORM_H
#include "q8b_spi.h"

/* Requires a verified identity DMA route for QUP0 SE6. */
int q8b_platform_enable(q8b_spi_t *spi);
int q8b_platform_enable_smmu(q8b_spi_t *spi);
/* Serialized owner only. Zero after verified detach, -2 retains quarantine.
 * A failed FIFO transaction still requires a reopen after clean detach. */
int q8b_platform_disable_smmu(q8b_spi_t *spi);
#endif
