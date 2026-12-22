/* Deterministic host model. Reuse the virtual panel and production solver.
 * Only full reports cost 5.4 ms each. No scheduler, queue, solver CPU time
 * or hardware scan phase is modeled. Busy time is not measured CPU usage.
 * Measure 60 s windows of completed reports; never round up the final read. */
#define main sensor_regressions
#include "sensor_test.c"
#undef main

#define WINDOW_NS 60000000000ULL
#define SPI_NS 5400000ULL

static unsigned counter(const char *key) {
    char s[512];
    gaokun_himax_status(s, sizeof(s));
    const char *p = strstr(s, key);
    unsigned n;
    assert(p && sscanf(p + strlen(key), "%u", &n) == 1);
    return n;
}

static unsigned window(const char *mode, unsigned active) {
    uint64_t start = now, longest = 0;
    unsigned base = reads, skips = counter("quiet_skips=");
    while (now + gaokun_himax_delay_us()*1000ULL + SPI_NS <= start + WINDOW_NS) {
        uint64_t prev = now;
        unsigned gap = gaokun_himax_delay_us();
        step();
        assert(now - prev == gap*1000ULL + SPI_NS);
        assert(last.count == active && !last.flags);
        if (now-prev > longest) longest = now-prev;
    }
    unsigned n = reads-base;
    assert(n && counter("quiet_skips=")-skips == (active || !strcmp(mode, "fast") ? 0 : n));
    printf("%s,%s,60,%u,%u,%llu,%llu\n", mode, active ? "contact" : "idle",
           n, counter("quiet_skips=")-skips, n*SPI_NS/1000, (unsigned long long)longest/1000);
    return n;
}

int main(void) {
    const char *modes[]={"fast","adaptive","eco","adaptive-dma"};
    unsigned idle[4], contact[4];
    puts("mode,phase,window_s,reads,quiet_skips,spi_busy_us,max_report_interval_us");
    for(unsigned i=0;i<4;i++) {
        dma_active = i == 3;
        memset(report,0,sizeof(report));
        report[0]=HIMAX_STREAM_MARKER;
        for(unsigned j=0;j<HIMAX_PIXELS;j++)report[2+j]=0x8000;
        gaokun_himax_init();
        assert(!gaokun_himax_mode(dma_active ? "adaptive" : modes[i]));
        for(unsigned j=0;j<60;j++)step(); /* Warm up past idle threshold. */
        idle[i]=window(modes[i],0);
        /* Touch immediately after the last completed idle read. A panel
         * latching at read START can add one more transfer to this delay. */
        uint64_t onset=now;
        bump(8,9);
        step();
        assert(last.count==1 && gaokun_himax_delay_us()==10000);
        if (dma_active) assert(now-onset == 10000000ULL + SPI_NS);
        fprintf(stderr,"%s: first contact after idle report %llu us, if latched at start %llu us\n",
                modes[i],(unsigned long long)(now-onset)/1000,(now-onset+SPI_NS)/1000);
        /* first_span covers the two scan starts, including the idle gap.
         * It is a software bound, not the time of physical contact. */
        assert(counter("first_count=") == 1);
        assert(counter("first_scan_us=") == SPI_NS/1000);
        assert(counter("first_span_us=") == (now-onset+SPI_NS)/1000);
        assert(counter("first_over20=") == 1);
        contact[i]=window(modes[i],1);
        assert(counter("first_count=") == 1);
        assert(contact[i]>=3600 && contact[i]==contact[0]);
    }
    assert(idle[0]>idle[1] && idle[1]>idle[2]);
    assert(idle[3] == idle[0]);
    /* A snapshot after publication restarts the full quiet period. On
     * subsequent clean DMA frames, publication consumes part of that gap. */
    publish_ns = 750000ULL;
    now += 31000000000ULL;
    step();
    assert(gaokun_himax_delay_us() == 10000);
    step();
    assert(gaokun_himax_delay_us() == 9250);
    uint64_t published = now;
    step();
    assert(now - published == 10000000ULL + SPI_NS);
    dma_active = false;
    step();
    assert(gaokun_himax_delay_us() == 10000);
    return 0;
}
