/*
 * tjs:hashing for EwokOS, backed by wolfSSL instead of mbedTLS.
 *
 * Mirrors the upstream module's JS surface: core.Hash(type) with update() and
 * finish(), plus the HASH_* constants.  Supported: MD5, SHA-1, SHA-224/256,
 * SHA-384/512, SHA-512/224, SHA-512/256 and SHA3-224/256/384/512.
 */

#include "private.h"
#include "txiki_net.h"
#include "utils.h"

#include <string.h>

#include <wolfssl/wolfcrypt/settings.h>
#include <wolfssl/wolfcrypt/md5.h>
#include <wolfssl/wolfcrypt/sha.h>
#include <wolfssl/wolfcrypt/sha256.h>
#include <wolfssl/wolfcrypt/sha512.h>
#include <wolfssl/wolfcrypt/sha3.h>

enum {
    HASH_MD5 = 0,
    HASH_SHA1,
    HASH_SHA224,
    HASH_SHA256,
    HASH_SHA384,
    HASH_SHA512,
    HASH_SHA512_224,
    HASH_SHA512_256,
    HASH_SHA3_224,
    HASH_SHA3_256,
    HASH_SHA3_384,
    HASH_SHA3_512,
    HASH_MAX,
};

static const int digest_sizes[] = {
    [HASH_MD5] = 16,
    [HASH_SHA1] = 20,
    [HASH_SHA224] = 28,
    [HASH_SHA256] = 32,
    [HASH_SHA384] = 48,
    [HASH_SHA512] = 64,
    [HASH_SHA512_224] = 28,
    [HASH_SHA512_256] = 32,
    [HASH_SHA3_224] = 28,
    [HASH_SHA3_256] = 32,
    [HASH_SHA3_384] = 48,
    [HASH_SHA3_512] = 64,
};

typedef struct {
    int type;
    union {
        wc_Md5 md5;
        wc_Sha sha1;
        wc_Sha256 sha256;
        wc_Sha512 sha512;
        wc_Sha3 sha3;
    } ctx;
} TJSHash;

static void hash_free_ctx(TJSHash *h) {
    switch (h->type) {
    case HASH_MD5:
        wc_Md5Free(&h->ctx.md5);
        break;
    case HASH_SHA1:
        wc_ShaFree(&h->ctx.sha1);
        break;
    case HASH_SHA224:
    case HASH_SHA256:
        wc_Sha256Free(&h->ctx.sha256);
        break;
    case HASH_SHA384:
    case HASH_SHA512:
    case HASH_SHA512_224:
    case HASH_SHA512_256:
        wc_Sha512Free(&h->ctx.sha512);
        break;
    case HASH_SHA3_224:
        wc_Sha3_224_Free(&h->ctx.sha3);
        break;
    case HASH_SHA3_256:
        wc_Sha3_256_Free(&h->ctx.sha3);
        break;
    case HASH_SHA3_384:
        wc_Sha3_384_Free(&h->ctx.sha3);
        break;
    case HASH_SHA3_512:
        wc_Sha3_512_Free(&h->ctx.sha3);
        break;
    }
}

static void tjs_hash_finalizer(JSRuntime *rt, JSValue val) {
    TJSHash *h = JS_GetOpaque(val, tjs__class_id_rt(rt, TJS_CLASS_HASH));
    if (h == NULL)
        return;
    hash_free_ctx(h);
    js_free_rt(rt, h);
}

static JSClassDef tjs_hash_class = {
    "Hash",
    .finalizer = tjs_hash_finalizer,
};

static int hash_init(TJSHash *h, int type) {
    switch (type) {
    case HASH_MD5:
        return wc_InitMd5(&h->ctx.md5);
    case HASH_SHA1:
        return wc_InitSha(&h->ctx.sha1);
    case HASH_SHA224:
        return wc_InitSha224(&h->ctx.sha256);
    case HASH_SHA256:
        return wc_InitSha256(&h->ctx.sha256);
    case HASH_SHA384:
        return wc_InitSha384(&h->ctx.sha512);
    case HASH_SHA512:
        return wc_InitSha512(&h->ctx.sha512);
    case HASH_SHA512_224:
        return wc_InitSha512_224(&h->ctx.sha512);
    case HASH_SHA512_256:
        return wc_InitSha512_256(&h->ctx.sha512);
    case HASH_SHA3_224:
        return wc_InitSha3_224(&h->ctx.sha3, NULL, INVALID_DEVID);
    case HASH_SHA3_256:
        return wc_InitSha3_256(&h->ctx.sha3, NULL, INVALID_DEVID);
    case HASH_SHA3_384:
        return wc_InitSha3_384(&h->ctx.sha3, NULL, INVALID_DEVID);
    case HASH_SHA3_512:
        return wc_InitSha3_512(&h->ctx.sha3, NULL, INVALID_DEVID);
    default:
        return -1;
    }
}

static int hash_update(TJSHash *h, const uint8_t *data, size_t len) {
    switch (h->type) {
    case HASH_MD5:
        return wc_Md5Update(&h->ctx.md5, data, (word32)len);
    case HASH_SHA1:
        return wc_ShaUpdate(&h->ctx.sha1, data, (word32)len);
    case HASH_SHA224:
        return wc_Sha224Update(&h->ctx.sha256, data, (word32)len);
    case HASH_SHA256:
        return wc_Sha256Update(&h->ctx.sha256, data, (word32)len);
    case HASH_SHA384:
        return wc_Sha384Update(&h->ctx.sha512, data, (word32)len);
    case HASH_SHA512:
        return wc_Sha512Update(&h->ctx.sha512, data, (word32)len);
    case HASH_SHA512_224:
        return wc_Sha512_224Update(&h->ctx.sha512, data, (word32)len);
    case HASH_SHA512_256:
        return wc_Sha512_256Update(&h->ctx.sha512, data, (word32)len);
    case HASH_SHA3_224:
        return wc_Sha3_224_Update(&h->ctx.sha3, data, (word32)len);
    case HASH_SHA3_256:
        return wc_Sha3_256_Update(&h->ctx.sha3, data, (word32)len);
    case HASH_SHA3_384:
        return wc_Sha3_384_Update(&h->ctx.sha3, data, (word32)len);
    case HASH_SHA3_512:
        return wc_Sha3_512_Update(&h->ctx.sha3, data, (word32)len);
    default:
        return -1;
    }
}

static int hash_final(TJSHash *h, uint8_t *out, size_t out_len) {
    (void)out_len;
    switch (h->type) {
    case HASH_MD5:
        return wc_Md5Final(&h->ctx.md5, out);
    case HASH_SHA1:
        return wc_ShaFinal(&h->ctx.sha1, out);
    case HASH_SHA224:
        return wc_Sha224Final(&h->ctx.sha256, out);
    case HASH_SHA256:
        return wc_Sha256Final(&h->ctx.sha256, out);
    case HASH_SHA384:
        return wc_Sha384Final(&h->ctx.sha512, out);
    case HASH_SHA512:
        return wc_Sha512Final(&h->ctx.sha512, out);
    case HASH_SHA512_224:
        return wc_Sha512_224Final(&h->ctx.sha512, out);
    case HASH_SHA512_256:
        return wc_Sha512_256Final(&h->ctx.sha512, out);
    case HASH_SHA3_224:
        return wc_Sha3_224_Final(&h->ctx.sha3, out);
    case HASH_SHA3_256:
        return wc_Sha3_256_Final(&h->ctx.sha3, out);
    case HASH_SHA3_384:
        return wc_Sha3_384_Final(&h->ctx.sha3, out);
    case HASH_SHA3_512:
        return wc_Sha3_512_Final(&h->ctx.sha3, out);
    default:
        return -1;
    }
}

static JSValue tjs_hash_constructor(JSContext *ctx, JSValue new_target,
                                    int argc, JSValue *argv) {
    (void)new_target;
    if (argc < 1)
        return JS_ThrowTypeError(ctx, "expected hash type argument");

    int32_t type;
    if (JS_ToInt32(ctx, &type, argv[0]))
        return JS_EXCEPTION;
    if (type < HASH_MD5 || type >= HASH_MAX)
        return JS_ThrowTypeError(ctx, "invalid hash type");

    JSValue obj = JS_NewObjectClass(ctx, tjs__class_id(ctx, TJS_CLASS_HASH));
    if (JS_IsException(obj))
        return obj;

    TJSHash *h = js_mallocz(ctx, sizeof(*h));
    if (h == NULL) {
        JS_FreeValue(ctx, obj);
        return JS_ThrowOutOfMemory(ctx);
    }

    h->type = type;
    if (hash_init(h, type) != 0) {
        js_free(ctx, h);
        JS_FreeValue(ctx, obj);
        return JS_ThrowPlainError(ctx, "failed to initialize hash context");
    }

    JS_SetOpaque(obj, h);
    return obj;
}

static JSValue tjs_hash_update(JSContext *ctx, JSValue this_val, int argc,
                               JSValue *argv) {
    TJSHash *h = JS_GetOpaque2(ctx, this_val, tjs__class_id(ctx, TJS_CLASS_HASH));
    if (h == NULL)
        return JS_EXCEPTION;
    if (argc < 1)
        return JS_ThrowTypeError(ctx, "expected data argument");

    int ret;
    if (JS_IsString(argv[0])) {
        size_t len;
        const char *str = JS_ToCStringLen(ctx, &len, argv[0]);
        if (str == NULL)
            return JS_EXCEPTION;
        ret = hash_update(h, (const uint8_t *)str, len);
        JS_FreeCString(ctx, str);
    } else {
        size_t len;
        uint8_t *data = JS_GetUint8Array(ctx, &len, argv[0]);
        if (data == NULL)
            return JS_EXCEPTION;
        ret = hash_update(h, data, len);
    }

    if (ret != 0)
        return JS_ThrowPlainError(ctx, "hash update failed");
    return JS_UNDEFINED;
}

static JSValue tjs_hash_finish(JSContext *ctx, JSValue this_val, int argc,
                               JSValue *argv) {
    (void)argc;
    (void)argv;
    TJSHash *h = JS_GetOpaque2(ctx, this_val, tjs__class_id(ctx, TJS_CLASS_HASH));
    if (h == NULL)
        return JS_EXCEPTION;

    uint8_t buf[64];
    int dsize = digest_sizes[h->type];
    if (hash_final(h, buf, sizeof(buf)) != 0) {
        hash_free_ctx(h);
        return JS_ThrowPlainError(ctx, "hash finish failed");
    }
    /* The context cannot be reused after final; free its internal state. */
    hash_free_ctx(h);
    h->type = -1;
    return JS_NewUint8ArrayCopy(ctx, buf, dsize);
}

static const JSCFunctionListEntry tjs_hash_proto_funcs[] = {
    TJS_CFUNC_DEF("update", 1, tjs_hash_update),
    TJS_CFUNC_DEF("finish", 0, tjs_hash_finish),
};

static const JSCFunctionListEntry tjs_hash_consts[] = {
    TJS_CONST(HASH_MD5),
    TJS_CONST(HASH_SHA1),
    TJS_CONST(HASH_SHA224),
    TJS_CONST(HASH_SHA256),
    TJS_CONST(HASH_SHA384),
    TJS_CONST(HASH_SHA512),
    TJS_CONST(HASH_SHA512_224),
    TJS_CONST(HASH_SHA512_256),
    TJS_CONST(HASH_SHA3_224),
    TJS_CONST(HASH_SHA3_256),
    TJS_CONST(HASH_SHA3_384),
    TJS_CONST(HASH_SHA3_512),
    TJS_CONST(HASH_MAX),
};

void tjs__mod_hashing_init(JSContext *ctx, JSValue ns) {
    JSValue proto, obj;

    tjs_net_global_init();

    CHECK_EQ(tjs__class_register(ctx, TJS_CLASS_HASH, &tjs_hash_class), 0);
    proto = JS_NewObject(ctx);
    JS_SetPropertyFunctionList(ctx, proto, tjs_hash_proto_funcs,
                               countof(tjs_hash_proto_funcs));
    JS_SetClassProto(ctx, tjs__class_id(ctx, TJS_CLASS_HASH), proto);

    obj = JS_NewCFunction2(ctx, tjs_hash_constructor, "Hash", 1,
                           JS_CFUNC_constructor, 0);
    JS_SetPropertyFunctionList(ctx, obj, tjs_hash_consts, countof(tjs_hash_consts));
    JS_DefinePropertyValueStr(ctx, ns, "Hash", obj, JS_PROP_C_W_E);
}
