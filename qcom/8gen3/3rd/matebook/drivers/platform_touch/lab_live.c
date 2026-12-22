#include "lab_ops.h"
#include "gaokun_hw.h"
#include <stdio.h>
#include <pthread.h>
#include <ewoksys/interrupt.h>
#include <ewoksys/proc.h>

int lab_se(void) {
    unsigned page = hw_page_size();
    if (page != 4096 && page != 16384 && page != 65536) return 1;
    unsigned offset = 0x998000U & (page - 1U);
    uintptr_t base = hw_device_map(0x5b100000U, 0x998000U - offset, page);
    if (!base) return 1;
    base += offset;
    /* No destructive reads, acknowledgements, GPIO or clock changes. */
    printf("SE6 snapshot page=%u fw=%x status=%x dma_if=%x dma_mode=%x dma_debug=%x irq_en=%x\n",
       page, hw_rd(base,0x068), hw_rd(base,0x040), hw_rd(base,0xe20),
       hw_rd(base,0x258), hw_rd(base,0xe40), hw_rd(base,0xe1c));
    printf("irq=%x tx_irq=%x rx_irq=%x tx_len=%u rx_len=%u\n",
       hw_rd(base,0x610),hw_rd(base,0xc40),hw_rd(base,0xd40),
       hw_rd(base,0xc54),hw_rd(base,0xd54));
    return 0;
}

/* Probe only our own soft interrupt path. Use the same wake protocol
 * as the driver, without binding or asserting any external IRQ. */
static int owner, send_rc;
static unsigned arrived, raw_irq, token_ok;
static int target_state = -1, target_core = -1, sender_core = -1;
static uint64_t sent, handled;
static void soft_handler(uint32_t irq, ewokos_addr_t token) {
    handled = hw_time();
    raw_irq = irq;
    token_ok = token == (uintptr_t)&arrived;
    if (irq == IRQ_SOFT && token_ok) {
        __atomic_store_n(&arrived, 1, __ATOMIC_RELEASE);
        proc_wakeup_by(owner, token);
    }
    syscall0(SYS_INTR_END);
}

static void *send_soft(void *arg) {
    (void)arg;
    usleep(5000);
    procinfo_t p;
    if (!proc_info(gettid(), &p)) sender_core = p.core;
    if (!proc_info(owner, &p)) {
        target_state = p.state;
        target_core = p.core;
    }
    sent = hw_time();
    send_rc = sys_soft_intr(owner, (uintptr_t)soft_handler, (uintptr_t)&arrived);
    return NULL;
}

static int soft_probe(int scoped) {
    raw_irq = token_ok = 0;
    sent = handled = 0;
    send_rc = sender_core = target_core = target_state = -1;
    __atomic_store_n(&arrived, 0, __ATOMIC_RELEASE);
    owner = getpid();
    pthread_t tid;
    uint64_t start = hw_time();
    if (!start || owner <= 0 || pthread_create(&tid, NULL, send_soft, NULL)) return 1;
    unsigned parks = 0;
    while (!__atomic_load_n(&arrived, __ATOMIC_ACQUIRE) && parks < 16) {
        uint64_t elapsed = hw_time() - start;
        if (elapsed >= 100000) break;
        parks++;
        proc_block_timeout(scoped ? (uintptr_t)&arrived : 0, 100000 - (unsigned)elapsed);
    }
    uint64_t resumed = hw_time();
    if (pthread_join(tid, NULL)) return 1;
    printf("scoped=%d sender_core=%d target_core=%d target_state=%d blocked=%u "
           "irq=%x token_ok=%u entered=%u sent_us=%llu handled_us=%llu resumed_us=%llu\n",
           scoped, sender_core, target_core, target_state, target_state == BLOCK,
           raw_irq, token_ok, handled != 0,
           (unsigned long long)(sent >= start ? sent-start : 0),
           (unsigned long long)(handled >= start ? handled-start : 0),
           (unsigned long long)(resumed-start));
    if (send_rc || !__atomic_load_n(&arrived, __ATOMIC_ACQUIRE) ||
        !sent || handled < sent || resumed < handled || resumed - start >= 100000) {
        printf("soft failed send=%d parks=%u elapsed_us=%llu\n", send_rc, parks,
               (unsigned long long)(resumed-start));
        return 1;
    }
    printf("soft delivered parks=%u send_to_isr_us=%llu isr_to_resume_us=%llu\n",
           parks, (unsigned long long)(handled-sent), (unsigned long long)(resumed-handled));
    return 0;
}

int lab_soft(void) { return soft_probe(0); }
int lab_scoped(void) { return soft_probe(1); }

int lab_soft10(void) {
    for (unsigned i = 0; i < 10; i++) {
        printf("sample=%u ", i+1);
        /* A timeout may leave a late injection pending. Never reuse
         * the token after a failed sample. */
        if (soft_probe(0)) return 1;
    }
    return 0;
}
