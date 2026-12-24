/*
 * Minimal mbedTLS X.509 surface for the netless txiki.js build.
 *
 * src/private.h embeds an mbedtls_x509_crt in TJSRuntime.  The TLS and
 * WebCrypto modules are not compiled in this build; only the type is needed.
 */
#ifndef TJS_FAKE_MBEDTLS_X509_CRT_H
#define TJS_FAKE_MBEDTLS_X509_CRT_H

typedef struct mbedtls_x509_crt {
    int dummy;
} mbedtls_x509_crt;

#endif /* TJS_FAKE_MBEDTLS_X509_CRT_H */
