/* SPDX-License-Identifier: GPL-2.0-only */
#include "qca_uart_protocol.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static uint8_t bytes[256 * 1024];

static unsigned load(const char *file)
{
    FILE *fp = fopen(file, "rb");
    assert(fp);
    unsigned n = fread(bytes, 1, sizeof(bytes), fp);
    assert(n > 0 && feof(fp));
    fclose(fp);
    return n;
}

int main(void)
{
    qca_h4_s rx = {0};
    assert(qca_h4_feed(&rx, 0xfd) == 2);
    assert(qca_h4_feed(&rx, 0xfe) == 3);
    assert(qca_h4_feed(&rx, 0xfc) == 4);
    uint8_t acl[] = {2, 1, 0, 3, 0, 4, 0xfd, 0xfe};
    for (unsigned i = 0; i < sizeof(acl); i++) assert(!qca_h4_feed(&rx, acl[i]));
    uint8_t version[] = {4, 14, 18, 1, 0, 0xfc, 0, 0x19, 0, 0x13, 0, 0, 0,
                         0, 0, 1, 2, 0, 0x12, 0, 0};
    for (unsigned i = 0; i < sizeof(version); i++)
        assert(qca_h4_feed(&rx, version[i]) == (i + 1 == sizeof(version)));
    qca_uart_version_s v;
    assert(qca_uart_version(rx.event, rx.used - 1, &v) < 0);
    assert(!qca_uart_version(rx.event, rx.used, &v));
    char patch[32], nvm[32];
    assert(!qca_uart_names(&v, 0, patch, nvm));
    assert(!strcmp(nvm, "wcnhpnv21g.bin"));
    unsigned mode, n = load(patch);
    assert(qca_uart_patch(bytes, n - 1, &v, &mode) < 0);
    assert(!qca_uart_patch(bytes, n, &v, &mode));
    const uint8_t address[] = {1, 2, 3, 4, 5, 2};
    for (int i = 0; i < 2; i++) {
        n = load(i ? "wcnhpnv21.bin" : nvm);
        assert(qca_uart_nvm(bytes, n - 1, address) < 0);
        assert(!qca_uart_nvm(bytes, n, address));
    }
    v.product++;
    assert(qca_uart_names(&v, 0, patch, nvm) < 0);
    return 0;
}
