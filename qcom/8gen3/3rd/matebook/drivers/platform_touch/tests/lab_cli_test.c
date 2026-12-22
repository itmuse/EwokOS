/* Compile the real command dispatcher twice. The live edition must link
 * without any exclusive, routing, or SPI implementation. */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#define Q8B_LAB_TEST
#define main dispatch
#include "../touch_dma_lab.c"
#undef main
static int call;
int lab_se(void) { call = 1; return 0; }
int lab_soft(void) { call = 2; return 0; }
int lab_scoped(void) { call = 11; return 0; }
int lab_soft10(void) { call = 12; return 0; }
int q8b_lab_snapshot(void) { call = 3; return 0; }
int q8b_lab_tables(void) { call = 4; return 0; }
static int denied = 1;
int lab_guard_check(void) { call = 5; return denied; }
#ifdef Q8B_LAB_OFFLINE
int lab_burst(unsigned stage) { assert(call == 5 && stage >= 1 && stage < 8); call = 20 + stage; return 0; }
int lab_sample(int share) { assert(call == 5); call = 28 + share; return 0; }
int lab_spi(int irq) { assert(call == 5); call = 9 + irq; return 0; }
int q8b_lab_route(unsigned stage) { assert(call == 5); call = 5 + stage; return 0; }
#endif
int main(void) {
    char *guard[] = {"touch_dma_lab","guard-only",NULL};
    assert(dispatch(2, guard) == 2 && call == 5);
    denied = 0;
    assert(!dispatch(2, guard) && call == 5);
    char *scoped[] = {"touch_dma_lab", "soft-scoped", NULL};
    assert(!dispatch(2, scoped) && call == 11);
    scoped[1] = "soft10";
    assert(!dispatch(2, scoped) && call == 12);
    char *commands[] = {"se","soft","snapshot","tables","cb","s2cr","route","dma","irq","fifo","panel-init"};
    for (int i = 0; i < 11; i++) {
        char *args[] = {"touch_dma_lab",commands[i],"--exclusive",NULL};
        call = 0;
        if (i < 4) {
            assert(!dispatch(2,args) && call == i+1);
            continue;
        }
        assert(dispatch(2,args) && !call);
#ifdef Q8B_LAB_OFFLINE
        denied = -1;
        assert(dispatch(3,args) && call == 5);
        denied = 0;
        assert(!dispatch(3,args) && call == i+2);
#else
        assert(dispatch(3,args) && !call);
#endif
    }
    char *stages[] = {"burst1","burst2","burst3","burst4","burst5","burst6","burst7","burst8","sample",
        "burst","burst0","burst9","burst11","burst1x","sample1"};
    for (unsigned i=0;i<sizeof(stages)/sizeof(*stages);i++) {
        char *args[] = {"touch_dma_lab",stages[i],"--exclusive","extra",NULL};
        call=0;
        assert(dispatch(2,args) == 2 && !call);
        assert(dispatch(4,args) == 2 && !call);
#ifdef Q8B_LAB_OFFLINE
        if (i < 9) {
            denied = 1;
            assert(dispatch(3,args) == 2 && call == 5);
            denied = 0;
            call = 0;
            assert(!dispatch(3,args) && call == (int)i + 21);
            continue;
        }
#endif
        assert(dispatch(3,args) == 2 && !call);
    }
    puts("Lab command isolation passed");
    return 0;
}
