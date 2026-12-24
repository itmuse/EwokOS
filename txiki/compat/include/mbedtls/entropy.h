/*
 * Minimal mbedTLS entropy surface for the netless txiki.js build.
 *
 * src/utils.c implements tjs__entropy_uv() (used by the TLS module) and only
 * needs this error code, which is passed through to callers.  The TLS module
 * itself is not compiled here.
 */
#ifndef TJS_FAKE_MBEDTLS_ENTROPY_H
#define TJS_FAKE_MBEDTLS_ENTROPY_H

#define MBEDTLS_ERR_ENTROPY_SOURCE_FAILED (-0x003C)

#endif /* TJS_FAKE_MBEDTLS_ENTROPY_H */
