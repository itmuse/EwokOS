/* SC8280XP spi@998000, GIC_SPI 607 level high. The 8gen3 BSP delivers
 * raw GIC INTIDs, including the 32 private interrupt slots. */
#include "q8b_platform.h"
#include "q8b_smmu.h"
#ifndef Q8B_PLATFORM_TEST
#include "gaokun_hw.h"
#include <ewoksys/dma.h>
#include <ewoksys/interrupt.h>
#include <ewoksys/proc.h>
#endif

#define SE6_IRQ (32U + 607U)
#define SE6_IRQ_EN 0xe1cU
#define POOL_BYTES (2U * Q8B_SPI_MAX_XFER)

static interrupt_handler_t se6_handler;
static int owner_pid;

static void se6_irq(uint32_t irq, ewokos_addr_t data)
{
    q8b_spi_t *spi = (q8b_spi_t *)data;
    if (irq != SE6_IRQ || !spi) return;
    q8b_dma_t *d = &spi->dma;
    /* Count actual GIC entries only, never the masked lab sampler.
     * Full duplex normally has at most three causes (TX/RX/M). */
    if (__atomic_load_n(&d->armed, __ATOMIC_ACQUIRE) && ++d->entries > 8) {
        hw_wr(spi->se, SE6_IRQ_EN, 0);
        d->storms++;
        __atomic_store_n(&d->armed, false, __ATOMIC_RELEASE);
        __atomic_store_n(&d->done, 2U, __ATOMIC_RELEASE);
    } else if (!q8b_dma_irq(spi)) return;
    proc_wakeup_by(owner_pid, (ewokos_addr_t)&d->done);
}

/* Cross-core IRQ injection uses a generic wake before the ISR can run.
 * A scoped park suppresses that wake until the timeout. Park generically
 * but keep the ISR wake token nonzero: a completed edge arriving before
 * the block is then consumed by proc_block_by_timeout. Recheck done after
 * any unrelated wake without extending the original deadline. */
static int wait_done(volatile uint32_t *done, unsigned timeout_us)
{
    uint64_t start = hw_time();
    for (unsigned parks = 0; parks < 32; ++parks) {
        if (__atomic_load_n(done, __ATOMIC_ACQUIRE))
            return 0;
        uint64_t elapsed = hw_time() - start;
        if (elapsed >= timeout_us)
            break;
        proc_block_timeout(0, timeout_us - (uint32_t)elapsed);
    }
    return __atomic_load_n(done, __ATOMIC_ACQUIRE) ? 0 : -1;
}

/* SC8280XP QUP0 wrapper stream (not the GPI DMA controller). Inspect
 * APPS-SMMU GR0 only. Never create, repoint or invalidate a stream. */
#define QUP0_SID 0x563U
#define SMMU_WINDOW 0x5b120000U
static bool se6_identity_route(void)
{
    uintptr_t base = hw_device_map(SMMU_WINDOW, 0x15000000U, 0x10000U);
    if (!base)
        return false;
    uint32_t control = hw_rd(base, 0);
    uint32_t id0 = hw_rd(base, 0x20);
    unsigned routes = id0 & 255U;
    unsigned sid_bits = (id0 >> 9) & 15U;
    /* Require stream matching, standard 15-bit SMR format, active SMMU. */
    if (!(id0 & (1U << 27)) || !routes || QUP0_SID >= (1U << sid_bits) ||
            (control & ((1U << 3) | 1U)))
        return false;
    bool matched = false;
    for (unsigned i = 0; i < routes; ++i) {
        uint32_t smr = hw_rd(base, 0x800U + 4U * i);
        if (!(smr & (1U << 31)) ||
                ((smr ^ QUP0_SID) & ~(smr >> 16) & 0x7fffU))
            continue;
        /* Only a single BYPASS entry is safe; reject FAULT, translation,
         * and multiple matching routes. */
        uint32_t route = hw_rd(base, 0xc00U + 4U * i);
        if (matched || ((route >> 16) & 3U) != 1U)
            return false;
        matched = true;
    }
    /* sCR0.USFCFG selects faults instead of bypass on unmatched streams. */
    return (matched || !(control & (1U << 10))) && hw_rd(base, 0) == control;
}

static int platform_enable_route(q8b_spi_t *spi, bool translated)
{
    if (!spi || !spi->ready || !spi->se || spi->se_pa != 0x00998000U ||
            spi->dma.enabled || spi->dma.faulted || se6_handler.data)
        return -1;

    uint32_t irq_en = 0;
    bool gated = false;
    uintptr_t va = 0;
    uint32_t bus_addr = 0;
    unsigned stride = Q8B_SPI_MAX_XFER;
    int rc = -3;
    if (translated) {
        /* Reject unavailable or active hardware before creating any route.
         * q8b_dma_enable checks again after IRQ registration. */
        if (!(hw_rd(spi->se, 0xe20U) & 1U) || (hw_rd(spi->se, 0x040U) & 1U) ||
                (hw_rd(spi->se, 0xe40U) & 3U))
            return -5;
        /* TX and RX need separate S1 pages for distinct permissions. */
        stride = 8192U;
        rc = q8b_smmu_map(&va, &bus_addr);
        if (rc == -2) {
            spi->dma.faulted = true;
            spi->ready = false;
            return -8;
        }
        if (rc)
            return rc;
        rc = -3;
        if (!va || !bus_addr || ((va | bus_addr) & 4095U) ||
                va > UINTPTR_MAX - (2U * stride - 1U) ||
                bus_addr > UINT32_MAX - (2U * stride - 1U))
            goto fail;
    } else {
        if (!se6_identity_route())
            return -7;
        va = dma_alloc(POOL_BYTES);
        if (!va)
            return -2;
        ewokos_addr_t pa = dma_phy_addr(va);
        if (!pa || ((pa | va) & 63U) || va > UINTPTR_MAX - (POOL_BYTES - 1U) ||
                pa > UINT32_MAX - (POOL_BYTES - 1U) ||
                dma_phy_addr(va + POOL_BYTES - 1U) != pa + POOL_BYTES - 1U)
            goto fail;
        bus_addr = (uint32_t)pa;
    }

    irq_en = hw_rd(spi->se, SE6_IRQ_EN);
    hw_wr(spi->se, SE6_IRQ_EN, 0);
    gated = true;
    if (translated && hw_rd(spi->se, SE6_IRQ_EN)) goto fail;
    owner_pid = getpid();
    se6_handler.handler = se6_irq;
    se6_handler.data = (ewokos_addr_t)spi;
    rc = -4;
    if (owner_pid > 0 && sys_interrupt_setup(SE6_IRQ, &se6_handler) == 0) {
        if (!q8b_dma_enable(spi, (void *)va, (void *)(va + stride),
                    bus_addr, bus_addr + stride, wait_done)) {
            if (translated) {
                spi->dma.route_ok = q8b_smmu_valid;
                if (q8b_dma_select(spi, false)) return -8;
            }
            return 0;
        }
        /* No descriptor has been submitted. Do not reactivate FIFO IRQs
         * with a live registration if unregister unexpectedly fails. */
        if (sys_interrupt_setup(SE6_IRQ, NULL) != 0) {
            spi->dma.faulted = true;
            spi->ready = false;
            return -6;
        }
        rc = -5;
    }
    se6_handler.data = 0;
fail:
    if (translated) {
        if (q8b_smmu_unmap() != 0) {
            spi->dma.faulted = true;
            spi->ready = false;
            return -8;
        }
    } else {
        dma_free(va);
    }
    if (gated) hw_wr(spi->se, SE6_IRQ_EN, irq_en);
    return rc;
}

int q8b_platform_enable(q8b_spi_t *spi)
{
    return platform_enable_route(spi, false);
}

int q8b_platform_enable_smmu(q8b_spi_t *spi)
{
    return platform_enable_route(spi, true);
}

int q8b_platform_disable_smmu(q8b_spi_t *spi)
{
    if (!spi || !spi->dma.enabled || !spi->dma.route_ok ||
            se6_handler.data != (ewokos_addr_t)spi || owner_pid != getpid())
        return -1;
    /* Even a failed command may still own either channel. Only detach
     * after both GENI and DMA are idle. Never recreate the FIFO interrupt
     * output: this driver polls FIFO and the line is level-triggered. */
    hw_wr(spi->se, SE6_IRQ_EN, 0);
    if (q8b_dma_select(spi, true) ||
            sys_interrupt_setup(SE6_IRQ, NULL) != 0) goto retain;
    se6_handler.data = 0;
    owner_pid = 0;
    if (q8b_dma_select(spi, true) || q8b_smmu_unmap()) goto retain;
    spi->dma.enabled = false;
    spi->dma.route_ok = NULL;
    spi->dma.tx = spi->dma.rx = NULL;
    spi->dma.tx_pa = spi->dma.rx_pa = 0;
    return 0;
retain:
    spi->dma.faulted = true;
    spi->ready = false;
    return -2;
}
