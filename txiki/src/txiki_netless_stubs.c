/*
 * Netless txiki.js support for EwokOS.
 *
 * The upstream txiki.js core unconditionally references libwebsockets and
 * mbedTLS from vm.c/private.h/modules.c/mod_engine.c, and registers modules
 * that need those libraries.
 *
 * This file supplies the remaining shims:
 *   - a module-init stub for the generic TLS module
 *   - a webcrypto object with the top-level constants the JS crypto polyfill
 *     reads during startup (calls throw "not available" instead)
 *
 * HttpClient, HttpServer and WebSocket use the upstream libwebsockets modules
 * (src/httpclient.c, src/httpserver.c, src/ws.c, src/lws-*.c) linked against
 * system/network/libs/libwebsockets-upstream.  tjs:hashing and miniz-backed
 * compression keep their native modules.  tjs.connect('tls') and SubtleCrypto
 * still fail at use time.
 */

#include "private.h"
#include "utils.h"

#include <string.h>

#include "quickjs.h"
#include "uv.h"

/* ------------------------------------------------------------------ */
/* Excluded lws/mbedTLS-backed modules                                 */
/* ------------------------------------------------------------------ */

void tjs__mod_tls_init(JSContext *ctx, JSValue ns) {
    (void)ctx;
    (void)ns;
}

void tjs__mod_tls_cleanup(TJSRuntime *qrt) {
    (void)qrt;
}

/* ------------------------------------------------------------------ */
/* Minimal WebCrypto surface                                           */
/* ------------------------------------------------------------------ */

/*
 * src/js/polyfills/crypto/helpers.js reads these constants at module load
 * time.  The values only need to be stable and distinct; every native call
 * is stubbed out, so the actual numbers are never interpreted.
 */
static JSValue tjs__crypto_stub(JSContext *ctx, JSValueConst this_val,
                                int argc, JSValueConst *argv) {
    (void)this_val;
    (void)argc;
    (void)argv;
    return JS_ThrowTypeError(ctx, "crypto is not available in this netless txiki build");
}

static JSValue tjs__crypto_fn(JSContext *ctx, const char *name) {
    return JS_NewCFunction(ctx, tjs__crypto_stub, name, 1);
}

static void tjs__crypto_const(JSContext *ctx, JSValue obj, const char *name,
                              int32_t value) {
    JS_SetPropertyStr(ctx, obj, name, JS_NewInt32(ctx, value));
}

static void tjs__crypto_fn_consts(JSContext *ctx, JSValue ns, const char *name,
                                  const char *const *consts, int count) {
    JSValue fn = tjs__crypto_fn(ctx, name);
    if (JS_IsException(fn))
        return;
    for (int i = 0; i < count; i++)
        tjs__crypto_const(ctx, fn, consts[i], i + 1);
    JS_SetPropertyStr(ctx, ns, name, fn);
}

void tjs__webcrypto_init(JSContext *ctx, JSValue ns) {
    static const char *const digest_consts[] = {
        "DIGEST_SHA1", "DIGEST_SHA256", "DIGEST_SHA384", "DIGEST_SHA512",
    };
    static const char *const cipher_consts[] = {
        "CIPHER_AES_CBC", "CIPHER_AES_CTR", "CIPHER_AES_GCM",
        "CIPHER_OP_ENCRYPT", "CIPHER_OP_DECRYPT",
    };
    static const char *const curve_consts[] = {
        "CURVE_P256", "CURVE_P384", "CURVE_P521",
    };
    static const char *const rsa_padding_consts[] = {
        "RSA_PADDING_PKCS1V15", "RSA_PADDING_PSS",
    };
    static const char *const aes_kw_consts[] = {
        "AES_KW_OP_WRAP", "AES_KW_OP_UNWRAP",
    };
    static const char *const plain_funcs[] = {
        "hmacSign", "pbkdf2", "hkdf", "ecdsaSign", "ecdsaVerify",
        "ecdhDeriveBits", "rsaGenerateKey", "rsaOaepEncrypt",
        "rsaOaepDecrypt", "rsaParseKey", "ecParseKey", "ecKeyToDer",
        "rsaExportJwk", "rsaImportJwk", "ecGetPublicKey",
        "ed25519GenerateKey", "ed25519Sign", "ed25519Verify",
        "ed25519GetPublicKey", "x25519GenerateKey", "x25519DeriveBits",
        "x25519GetPublicKey",
    };
    JSValue wc = JS_NewObject(ctx);

    if (JS_IsException(wc))
        return;

    tjs__crypto_fn_consts(ctx, wc, "digest", digest_consts,
                          (int)countof(digest_consts));
    tjs__crypto_fn_consts(ctx, wc, "cipher", cipher_consts,
                          (int)countof(cipher_consts));
    tjs__crypto_fn_consts(ctx, wc, "ecGenerateKey", curve_consts,
                          (int)countof(curve_consts));
    tjs__crypto_fn_consts(ctx, wc, "rsaSign", rsa_padding_consts,
                          (int)countof(rsa_padding_consts));
    tjs__crypto_fn_consts(ctx, wc, "rsaVerify", rsa_padding_consts,
                          (int)countof(rsa_padding_consts));
    tjs__crypto_fn_consts(ctx, wc, "aesKw", aes_kw_consts,
                          (int)countof(aes_kw_consts));

    for (size_t i = 0; i < countof(plain_funcs); i++) {
        JSValue fn = tjs__crypto_fn(ctx, plain_funcs[i]);
        if (!JS_IsException(fn))
            JS_SetPropertyStr(ctx, wc, plain_funcs[i], fn);
    }

    JS_SetPropertyStr(ctx, ns, "webcrypto", wc);
}
