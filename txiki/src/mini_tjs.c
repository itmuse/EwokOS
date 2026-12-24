/*
 * mini_tjs.c - stage-0/1 bootstrap runtime for the txiki.js port.
 *
 * This is deliberately NOT the full txiki.js runtime yet.  It is the build
 * skeleton that proves the QuickJS-ng + libuv stack assembled by this
 * project runs on EwokOS, while upstream txiki.js is still coupled to
 * libwebsockets + mbedTLS (see docs/txiki-js-ewokos-porting-analysis.md).
 *
 * Supported surface:
 *   tjs --version
 *   tjs -e "console.log('hi')"
 *   tjs script.js
 *   console.log/error/warn/info
 *   print
 *   setTimeout/setInterval/clearTimeout/clearInterval
 *   tjs.version, tjs.args, tjs.env, tjs.getenv, tjs.cwd
 *   tjs.readFile, tjs.writeFile, tjs.exit
 *
 * Not supported yet: ES modules, fetch/WebSocket/TLS, Worker, child_process.
 */

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "quickjs.h"
#include "uv.h"

#define MINI_TJS_VERSION "0.1.0-ewokos"

static JSRuntime *g_rt;
static JSContext *g_ctx;
static uv_loop_t g_loop;
static int g_argc;
static char **g_argv;
static int g_exit_code;
static int64_t g_next_timer_id = 1;

typedef struct TJSTimer {
    uv_timer_t handle;
    JSValue cb;
    JSValue *args;
    int argc;
    int64_t id;
    bool repeat;
    struct TJSTimer *next;
} TJSTimer;

static TJSTimer *g_timers;

static void print_exception(JSContext *ctx) {
    JSValue exc = JS_GetException(ctx);
    const char *s = JS_ToCString(ctx, exc);
    if (s != NULL) {
        fprintf(stderr, "Uncaught %s\n", s);
        JS_FreeCString(ctx, s);
    } else {
        fprintf(stderr, "Uncaught exception\n");
        JS_FreeValue(ctx, JS_GetException(ctx));
    }
    JS_FreeValue(ctx, exc);
    fflush(stderr);
}

/* ------------------------------------------------------------------ */
/* Timers                                                              */
/* ------------------------------------------------------------------ */

static void timer_remove(TJSTimer *t) {
    TJSTimer **p = &g_timers;
    while (*p != NULL) {
        if (*p == t) {
            *p = t->next;
            return;
        }
        p = &(*p)->next;
    }
}

static void timer_close_cb(uv_handle_t *handle) {
    TJSTimer *t = (TJSTimer *)handle->data;
    JS_FreeValue(g_ctx, t->cb);
    for (int i = 0; i < t->argc; i++)
        JS_FreeValue(g_ctx, t->args[i]);
    free(t->args);
    free(t);
}

static void timer_dispose(TJSTimer *t) {
    if (t == NULL || uv_is_closing((uv_handle_t *)&t->handle))
        return;
    timer_remove(t);
    uv_timer_stop(&t->handle);
    uv_close((uv_handle_t *)&t->handle, timer_close_cb);
}

static void timer_cb(uv_timer_t *handle) {
    TJSTimer *t = (TJSTimer *)handle->data;
    JSValue ret = JS_Call(g_ctx, t->cb, JS_UNDEFINED, t->argc, t->args);
    if (JS_IsException(ret)) {
        print_exception(g_ctx);
        timer_dispose(t);
        return;
    }
    JS_FreeValue(g_ctx, ret);

    if (!t->repeat)
        timer_dispose(t);
}

static TJSTimer *timer_find(int64_t id) {
    for (TJSTimer *t = g_timers; t != NULL; t = t->next)
        if (t->id == id)
            return t;
    return NULL;
}

static JSValue js_set_timer(JSContext *ctx, JSValueConst this_val, int argc,
                            JSValueConst *argv, bool repeat) {
    double ms = 0;

    (void)this_val;
    if (argc < 1 || !JS_IsFunction(ctx, argv[0]))
        return JS_ThrowTypeError(ctx, "callback must be a function");
    if (argc > 1 && JS_ToFloat64(ctx, &ms, argv[1]))
        return JS_EXCEPTION;
    if (!(ms >= 0))
        ms = 0;
    if (ms > 2147483647.0)
        ms = 2147483647.0;

    TJSTimer *t = (TJSTimer *)calloc(1, sizeof(*t));
    if (t == NULL)
        return JS_ThrowOutOfMemory(ctx);

    t->cb = JS_DupValue(ctx, argv[0]);
    t->argc = argc > 2 ? argc - 2 : 0;
    if (t->argc > 0) {
        t->args = (JSValue *)calloc((size_t)t->argc, sizeof(JSValue));
        if (t->args == NULL) {
            JS_FreeValue(ctx, t->cb);
            free(t);
            return JS_ThrowOutOfMemory(ctx);
        }
        for (int i = 0; i < t->argc; i++)
            t->args[i] = JS_DupValue(ctx, argv[i + 2]);
    }
    t->id = g_next_timer_id++;
    t->repeat = repeat;
    t->next = g_timers;
    g_timers = t;

    uv_timer_init(&g_loop, &t->handle);
    t->handle.data = t;
    uv_timer_start(&t->handle, timer_cb, (uint64_t)ms,
                   repeat ? (uint64_t)ms : 0);

    return JS_NewInt64(ctx, t->id);
}

static JSValue js_set_timeout(JSContext *ctx, JSValueConst this_val, int argc,
                              JSValueConst *argv) {
    return js_set_timer(ctx, this_val, argc, argv, false);
}

static JSValue js_set_interval(JSContext *ctx, JSValueConst this_val, int argc,
                               JSValueConst *argv) {
    return js_set_timer(ctx, this_val, argc, argv, true);
}

static JSValue js_clear_timer(JSContext *ctx, JSValueConst this_val, int argc,
                              JSValueConst *argv) {
    int64_t id;

    (void)this_val;
    if (argc < 1)
        return JS_UNDEFINED;
    if (JS_ToInt64(ctx, &id, argv[0]))
        return JS_EXCEPTION;
    timer_dispose(timer_find(id));
    return JS_UNDEFINED;
}

/* ------------------------------------------------------------------ */
/* Console                                                             */
/* ------------------------------------------------------------------ */

static void print_value(JSContext *ctx, FILE *out, JSValueConst value) {
    const char *s = JS_ToCString(ctx, value);
    if (s == NULL) {
        JS_FreeValue(ctx, JS_GetException(ctx));
        fputs("[object]", out);
        return;
    }
    fputs(s, out);
    JS_FreeCString(ctx, s);
}

static JSValue js_print_to(JSContext *ctx, int argc, JSValueConst *argv,
                           FILE *out) {
    for (int i = 0; i < argc; i++) {
        if (i > 0)
            fputc(' ', out);
        print_value(ctx, out, argv[i]);
    }
    fputc('\n', out);
    fflush(out);
    return JS_UNDEFINED;
}

static JSValue js_console_log(JSContext *ctx, JSValueConst this_val, int argc,
                              JSValueConst *argv) {
    (void)this_val;
    return js_print_to(ctx, argc, argv, stdout);
}

static JSValue js_console_error(JSContext *ctx, JSValueConst this_val, int argc,
                                JSValueConst *argv) {
    (void)this_val;
    return js_print_to(ctx, argc, argv, stderr);
}

/* ------------------------------------------------------------------ */
/* tjs object                                                          */
/* ------------------------------------------------------------------ */

static char *read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    long size;
    char *buf;

    if (f == NULL)
        return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    size = ftell(f);
    if (size < 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    buf = (char *)malloc((size_t)size + 1);
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    if (size > 0 && fread(buf, 1, (size_t)size, f) != (size_t)size) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    buf[size] = '\0';
    *out_len = (size_t)size;
    return buf;
}

static JSValue js_tjs_read_file(JSContext *ctx, JSValueConst this_val, int argc,
                                JSValueConst *argv) {
    const char *path;
    size_t len = 0;
    char *buf;
    JSValue ret;

    (void)this_val;
    if (argc < 1)
        return JS_ThrowTypeError(ctx, "readFile expects a path");
    path = JS_ToCString(ctx, argv[0]);
    if (path == NULL)
        return JS_EXCEPTION;
    buf = read_file(path, &len);
    if (buf == NULL) {
        JS_ThrowTypeError(ctx, "cannot read '%s': %s", path, strerror(errno));
        JS_FreeCString(ctx, path);
        return JS_EXCEPTION;
    }
    ret = JS_NewStringLen(ctx, buf, len);
    free(buf);
    JS_FreeCString(ctx, path);
    return ret;
}

static JSValue js_tjs_write_file(JSContext *ctx, JSValueConst this_val, int argc,
                                 JSValueConst *argv) {
    const char *path;
    const char *data;
    size_t len;
    FILE *f;
    int rc;

    (void)this_val;
    if (argc < 2)
        return JS_ThrowTypeError(ctx, "writeFile expects path and data");
    path = JS_ToCString(ctx, argv[0]);
    if (path == NULL)
        return JS_EXCEPTION;
    data = JS_ToCStringLen(ctx, &len, argv[1]);
    if (data == NULL) {
        JS_FreeCString(ctx, path);
        return JS_EXCEPTION;
    }
    f = fopen(path, "wb");
    if (f == NULL) {
        JS_ThrowTypeError(ctx, "cannot write '%s': %s", path, strerror(errno));
        JS_FreeCString(ctx, data);
        JS_FreeCString(ctx, path);
        return JS_EXCEPTION;
    }
    rc = (len == 0 || fwrite(data, 1, len, f) == len) ? 0 : -1;
    fclose(f);
    JS_FreeCString(ctx, data);
    JS_FreeCString(ctx, path);
    if (rc != 0)
        return JS_ThrowTypeError(ctx, "write failed");
    return JS_UNDEFINED;
}

static JSValue js_tjs_getenv(JSContext *ctx, JSValueConst this_val, int argc,
                             JSValueConst *argv) {
    const char *name;
    const char *value;

    (void)this_val;
    if (argc < 1)
        return JS_UNDEFINED;
    name = JS_ToCString(ctx, argv[0]);
    if (name == NULL)
        return JS_EXCEPTION;
    value = getenv(name);
    JS_FreeCString(ctx, name);
    return value != NULL ? JS_NewString(ctx, value) : JS_UNDEFINED;
}

static JSValue js_tjs_cwd(JSContext *ctx, JSValueConst this_val, int argc,
                          JSValueConst *argv) {
    char buf[512];

    (void)this_val;
    (void)argc;
    (void)argv;
    if (getcwd(buf, sizeof(buf)) == NULL)
        return JS_ThrowTypeError(ctx, "getcwd failed");
    return JS_NewString(ctx, buf);
}

static JSValue js_tjs_exit(JSContext *ctx, JSValueConst this_val, int argc,
                           JSValueConst *argv) {
    int32_t code = 0;

    (void)this_val;
    if (argc > 0 && JS_ToInt32(ctx, &code, argv[0]))
        return JS_EXCEPTION;
    g_exit_code = code;
    uv_stop(&g_loop);
    return JS_UNDEFINED;
}

/* ------------------------------------------------------------------ */
/* Bootstrap                                                           */
/* ------------------------------------------------------------------ */

static JSValue make_env_object(JSContext *ctx) {
    extern char **environ;
    JSValue env = JS_NewObject(ctx);

    if (JS_IsException(env))
        return env;
    for (char **p = environ; p != NULL && *p != NULL; p++) {
        char *eq = strchr(*p, '=');
        if (eq == NULL)
            continue;
        size_t nlen = (size_t)(eq - *p);
        char *name = (char *)malloc(nlen + 1);
        if (name == NULL)
            continue;
        memcpy(name, *p, nlen);
        name[nlen] = '\0';
        JS_SetPropertyStr(ctx, env, name, JS_NewString(ctx, eq + 1));
        free(name);
    }
    return env;
}

static int install_globals(JSContext *ctx) {
    JSValue global = JS_GetGlobalObject(ctx);
    JSValue console = JS_NewObject(ctx);
    JSValue tjs = JS_NewObject(ctx);
    JSValue args = JS_NewArray(ctx);

    if (JS_IsException(global) || JS_IsException(console) ||
            JS_IsException(tjs) || JS_IsException(args))
        return -1;

    JS_SetPropertyStr(ctx, console, "log",
                      JS_NewCFunction(ctx, js_console_log, "log", 1));
    JS_SetPropertyStr(ctx, console, "info",
                      JS_NewCFunction(ctx, js_console_log, "info", 1));
    JS_SetPropertyStr(ctx, console, "warn",
                      JS_NewCFunction(ctx, js_console_error, "warn", 1));
    JS_SetPropertyStr(ctx, console, "error",
                      JS_NewCFunction(ctx, js_console_error, "error", 1));
    JS_SetPropertyStr(ctx, global, "console", console);

    JS_SetPropertyStr(ctx, global, "print",
                      JS_NewCFunction(ctx, js_console_log, "print", 1));
    JS_SetPropertyStr(ctx, global, "setTimeout",
                      JS_NewCFunction(ctx, js_set_timeout, "setTimeout", 2));
    JS_SetPropertyStr(ctx, global, "setInterval",
                      JS_NewCFunction(ctx, js_set_interval, "setInterval", 2));
    JS_SetPropertyStr(ctx, global, "clearTimeout",
                      JS_NewCFunction(ctx, js_clear_timer, "clearTimeout", 1));
    JS_SetPropertyStr(ctx, global, "clearInterval",
                      JS_NewCFunction(ctx, js_clear_timer, "clearInterval", 1));

    for (int i = 0; i < g_argc; i++)
        JS_SetPropertyUint32(ctx, args, (uint32_t)i,
                             JS_NewString(ctx, g_argv[i]));

    JS_SetPropertyStr(ctx, tjs, "version", JS_NewString(ctx, MINI_TJS_VERSION));
    JS_SetPropertyStr(ctx, tjs, "args", args);
    JS_SetPropertyStr(ctx, tjs, "env", make_env_object(ctx));
    JS_SetPropertyStr(ctx, tjs, "getenv",
                      JS_NewCFunction(ctx, js_tjs_getenv, "getenv", 1));
    JS_SetPropertyStr(ctx, tjs, "cwd",
                      JS_NewCFunction(ctx, js_tjs_cwd, "cwd", 0));
    JS_SetPropertyStr(ctx, tjs, "readFile",
                      JS_NewCFunction(ctx, js_tjs_read_file, "readFile", 1));
    JS_SetPropertyStr(ctx, tjs, "writeFile",
                      JS_NewCFunction(ctx, js_tjs_write_file, "writeFile", 2));
    JS_SetPropertyStr(ctx, tjs, "exit",
                      JS_NewCFunction(ctx, js_tjs_exit, "exit", 1));
    JS_SetPropertyStr(ctx, global, "tjs", tjs);

    JS_FreeValue(ctx, global);
    return 0;
}

static int eval_buffer(const char *filename, const char *buf, size_t len) {
    JSValue ret = JS_Eval(g_ctx, buf, len, filename, JS_EVAL_TYPE_GLOBAL);

    if (JS_IsException(ret)) {
        print_exception(g_ctx);
        JS_FreeValue(g_ctx, ret);
        return -1;
    }
    JS_FreeValue(g_ctx, ret);
    return 0;
}

static void close_all_timers(void) {
    while (g_timers != NULL)
        timer_dispose(g_timers);
    /* Let the close callbacks run and free the JS values. */
    uv_run(&g_loop, UV_RUN_NOWAIT);
}

static void usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s [--version] [-e code] [script.js]\n"
            "  stage-0/1 bootstrap runtime: QuickJS-ng + libuv on EwokOS\n",
            argv0);
}

int main(int argc, char **argv) {
    const char *filename = "<eval>";
    const char *code = NULL;
    char *file_buf = NULL;
    size_t file_len = 0;
    int rc = 0;
    int eval_rc = 0;

    g_argc = argc;
    g_argv = argv;

    if (argc >= 2 && (strcmp(argv[1], "--version") == 0 ||
                      strcmp(argv[1], "-v") == 0)) {
        printf("tjs %s (QuickJS-ng + libuv bootstrap)\n", MINI_TJS_VERSION);
        return 0;
    }
    if (argc >= 2 && (strcmp(argv[1], "--help") == 0 ||
                      strcmp(argv[1], "-h") == 0)) {
        usage(argv[0]);
        return 0;
    }
    if (argc >= 3 && strcmp(argv[1], "-e") == 0) {
        code = argv[2];
        filename = "<eval>";
    } else if (argc >= 2 && argv[1][0] != '\0') {
        filename = argv[1];
        file_buf = read_file(filename, &file_len);
        if (file_buf == NULL) {
            fprintf(stderr, "tjs: cannot read '%s': %s\n", filename,
                    strerror(errno));
            return 1;
        }
        code = file_buf;
    } else {
        usage(argv[0]);
        return 1;
    }

    if (uv_loop_init(&g_loop) != 0) {
        fprintf(stderr, "tjs: uv_loop_init failed\n");
        free(file_buf);
        return 1;
    }

    g_rt = JS_NewRuntime();
    if (g_rt == NULL) {
        fprintf(stderr, "tjs: JS_NewRuntime failed\n");
        uv_loop_close(&g_loop);
        free(file_buf);
        return 1;
    }
    JS_SetMemoryLimit(g_rt, 256u * 1024u * 1024u);
    JS_SetMaxStackSize(g_rt, 384u * 1024u);

    g_ctx = JS_NewContext(g_rt);
    if (g_ctx == NULL) {
        fprintf(stderr, "tjs: JS_NewContext failed\n");
        JS_FreeRuntime(g_rt);
        uv_loop_close(&g_loop);
        free(file_buf);
        return 1;
    }

    if (install_globals(g_ctx) != 0) {
        fprintf(stderr, "tjs: failed to install globals\n");
        rc = 1;
        goto done;
    }

    eval_rc = eval_buffer(filename, code, code == file_buf ? file_len
                                                           : strlen(code));
    if (eval_rc != 0) {
        rc = g_exit_code != 0 ? g_exit_code : 1;
        goto done;
    }

    uv_run(&g_loop, UV_RUN_DEFAULT);
    rc = g_exit_code;

done:
    close_all_timers();
    JS_FreeContext(g_ctx);
    g_ctx = NULL;
    JS_FreeRuntime(g_rt);
    g_rt = NULL;
    uv_loop_close(&g_loop);
    free(file_buf);
    return rc;
}
