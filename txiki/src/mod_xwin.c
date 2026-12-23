/*
 * Minimal EwokOS X window binding for txiki.js.
 *
 * The game owns a CPU ARGB canvas.  JS draws with fillRect/clear/pixel and
 * calls present(); the X server callback copies the canvas into the window
 * graph.  Events are pumped from a JS timer with poll(), so the libuv loop
 * stays in charge (no separate x_run() thread).
 */

#include "private.h"

#include <stdlib.h>
#include <string.h>

#include <x/x.h>
#include <x/xevent.h>
#include <x/xwin.h>
#include <graph/graph.h>
#include <ewoksys/keydef.h>

#define TJS_XWIN_KEY_QUEUE 64

typedef struct {
    x_t x;
    bool x_ready;
    xwin_t *win;
    uint32_t *canvas;
    int width;
    int height;
    bool closed;
    int keys[TJS_XWIN_KEY_QUEUE];
    int key_head;
    int key_tail;
} TJSXWin;

static TJSXWin g_xwin;

static int tjs_xwin_min(int a, int b) {
    return a < b ? a : b;
}

static void tjs_xwin_push_key(int key) {
    int next = (g_xwin.key_tail + 1) % TJS_XWIN_KEY_QUEUE;

    if (next == g_xwin.key_head)
        return; /* full: drop the newest key */
    g_xwin.keys[g_xwin.key_tail] = key;
    g_xwin.key_tail = next;
}

static void tjs_xwin_on_repaint(xwin_t *win, graph_t *g) {
    (void)win;

    if (!g || !g->buffer || !g_xwin.canvas)
        return;

    int w = tjs_xwin_min(g->w, g_xwin.width);
    int h = tjs_xwin_min(g->h, g_xwin.height);

    for (int y = 0; y < h; y++) {
        memcpy(g->buffer + (size_t)y * (size_t)g->w,
               g_xwin.canvas + (size_t)y * (size_t)g_xwin.width,
               (size_t)w * sizeof(uint32_t));
    }
}

static bool tjs_xwin_on_close(xwin_t *win) {
    (void)win;
    g_xwin.closed = true;
    return true;
}

static void tjs_xwin_on_event(xwin_t *win, xevent_t *ev) {
    if (!ev)
        return;

    if (ev->type == XEVT_IM) {
        int key = ev->value.im.value;

        if (key == KEY_ESC) {
            g_xwin.closed = true;
            xwin_close(win);
            return;
        }
        tjs_xwin_push_key(key);
    }
    else if (ev->type == XEVT_MOUSE) {
        /* Clicking the window should give it keyboard focus. */
        vfs_fcntl(win->fd, XWIN_CNTL_TRY_FOCUS, NULL, NULL);
    }
}

static int tjs_xwin_ensure_init(void) {
    if (g_xwin.x_ready)
        return 0;

    x_init(&g_xwin.x, NULL);
    g_xwin.x_ready = true;
    return 0;
}

static void tjs_xwin_free_canvas(void) {
    free(g_xwin.canvas);
    g_xwin.canvas = NULL;
}

static void tjs_xwin_teardown(void) {
    if (g_xwin.win) {
        xwin_close(g_xwin.win);
        xwin_destroy(g_xwin.win);
        g_xwin.win = NULL;
    }
    tjs_xwin_free_canvas();
    g_xwin.closed = true;
    g_xwin.x_ready = false;
    g_xwin.key_head = g_xwin.key_tail = 0;
}

static JSValue tjs_xwin_open(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
    (void)this_val;

    int w = 600, h = 480;
    const char *title = "txiki.js";

    if ((argc > 0 && JS_ToInt32(ctx, &w, argv[0])) ||
        (argc > 1 && JS_ToInt32(ctx, &h, argv[1])))
        return JS_EXCEPTION;
    if (argc > 2) {
        title = JS_ToCString(ctx, argv[2]);
        if (!title)
            return JS_EXCEPTION;
    }

    if (w < 64 || h < 64 || w > 4096 || h > 4096) {
        if (title && argc > 2)
            JS_FreeCString(ctx, title);
        return JS_ThrowRangeError(ctx, "invalid window size");
    }

    tjs_xwin_teardown();
    tjs_xwin_ensure_init();

    g_xwin.width = w;
    g_xwin.height = h;
    g_xwin.canvas = (uint32_t *)calloc((size_t)w * (size_t)h, sizeof(uint32_t));
    if (!g_xwin.canvas) {
        if (title && argc > 2)
            JS_FreeCString(ctx, title);
        return JS_ThrowOutOfMemory(ctx);
    }

    g_xwin.closed = false;
    g_xwin.key_head = g_xwin.key_tail = 0;
    g_xwin.win = xwin_open(&g_xwin.x, -1, 64, 48, w, h, title ? title : "txiki.js",
                           XWIN_STYLE_NORMAL | XWIN_STYLE_NO_RESIZE);
    if (title && argc > 2)
        JS_FreeCString(ctx, title);

    if (!g_xwin.win) {
        tjs_xwin_free_canvas();
        return JS_ThrowPlainError(ctx, "failed to open X window");
    }

    g_xwin.win->data = &g_xwin;
    g_xwin.win->on_repaint = tjs_xwin_on_repaint;
    g_xwin.win->on_event = tjs_xwin_on_event;
    g_xwin.win->on_close = tjs_xwin_on_close;
    xwin_set_visible(g_xwin.win, true);
    /* Route keyboard through the input-method proxy, like xterm does;
     * without this no XEVT_IM key events reach on_event(). */
    xwin_call_xim(g_xwin.win, true);

    return JS_UNDEFINED;
}

static JSValue tjs_xwin_clear(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
    (void)ctx;
    (void)this_val;

    uint32_t color = 0xff000000;
    if (argc > 0 && JS_ToUint32(ctx, &color, argv[0]))
        return JS_EXCEPTION;
    if (!g_xwin.canvas)
        return JS_UNDEFINED;

    size_t n = (size_t)g_xwin.width * (size_t)g_xwin.height;
    for (size_t i = 0; i < n; i++)
        g_xwin.canvas[i] = color;
    return JS_UNDEFINED;
}

static JSValue tjs_xwin_fill_rect(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
    (void)this_val;

    int x, y, w, h;
    uint32_t color = 0xffffffff;

    if (argc < 4 || !g_xwin.canvas)
        return JS_UNDEFINED;
    if (JS_ToInt32(ctx, &x, argv[0]) || JS_ToInt32(ctx, &y, argv[1]) ||
        JS_ToInt32(ctx, &w, argv[2]) || JS_ToInt32(ctx, &h, argv[3]) ||
        (argc > 4 && JS_ToUint32(ctx, &color, argv[4])))
        return JS_EXCEPTION;
    if (!g_xwin.canvas || w <= 0 || h <= 0)
        return JS_UNDEFINED;

    int x0 = x < 0 ? 0 : x;
    int y0 = y < 0 ? 0 : y;
    int64_t x1 = (int64_t)x + w;
    int64_t y1 = (int64_t)y + h;
    if (x1 > g_xwin.width)
        x1 = g_xwin.width;
    if (y1 > g_xwin.height)
        y1 = g_xwin.height;

    for (int yy = y0; yy < y1; yy++) {
        uint32_t *row = g_xwin.canvas + (size_t)yy * (size_t)g_xwin.width;
        for (int xx = x0; xx < x1; xx++)
            row[xx] = color;
    }
    return JS_UNDEFINED;
}

static JSValue tjs_xwin_pixel(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
    (void)this_val;

    int x, y;
    uint32_t color = 0xffffffff;

    if (argc < 2 || !g_xwin.canvas)
        return JS_UNDEFINED;
    if (JS_ToInt32(ctx, &x, argv[0]) || JS_ToInt32(ctx, &y, argv[1]) ||
        (argc > 2 && JS_ToUint32(ctx, &color, argv[2])))
        return JS_EXCEPTION;

    if (g_xwin.canvas && x >= 0 && y >= 0 && x < g_xwin.width && y < g_xwin.height)
        g_xwin.canvas[(size_t)y * (size_t)g_xwin.width + (size_t)x] = color;
    return JS_UNDEFINED;
}

static JSValue tjs_xwin_focus(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
    (void)ctx;
    (void)this_val;
    (void)argc;
    (void)argv;

    if (g_xwin.win && !g_xwin.closed)
        vfs_fcntl(g_xwin.win->fd, XWIN_CNTL_TRY_FOCUS, NULL, NULL);
    return JS_UNDEFINED;
}

static JSValue tjs_xwin_present(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
    (void)ctx;
    (void)this_val;
    (void)argc;
    (void)argv;

    if (g_xwin.win && !g_xwin.closed)
        xwin_repaint(g_xwin.win);
    return JS_UNDEFINED;
}

/* Returns the next key code, -1 when the queue is empty, or -2 once the
 * window has been closed.  Also dispatches pending X events, so it must be
 * called regularly by the JS timer. */
static JSValue tjs_xwin_poll(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
    (void)ctx;
    (void)this_val;
    (void)argc;
    (void)argv;

    if (g_xwin.x_ready) {
        xevent_t ev;
        while (x_poll_event(&g_xwin.x, &ev) == 0)
            xwin_dispatch_event(&g_xwin.x, &ev);
        xwin_retry_pending_presents();
    }

    if (g_xwin.key_head != g_xwin.key_tail) {
        int key = g_xwin.keys[g_xwin.key_head];
        g_xwin.key_head = (g_xwin.key_head + 1) % TJS_XWIN_KEY_QUEUE;
        return JS_NewInt32(ctx, key);
    }
    if (g_xwin.closed)
        return JS_NewInt32(ctx, -2);
    return JS_NewInt32(ctx, -1);
}

static JSValue tjs_xwin_close(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
    (void)ctx;
    (void)this_val;
    (void)argc;
    (void)argv;

    tjs_xwin_teardown();
    return JS_UNDEFINED;
}

static JSValue tjs_xwin_size(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
    (void)this_val;
    (void)argc;
    (void)argv;

    JSValue obj = JS_NewObject(ctx);
    JS_SetPropertyStr(ctx, obj, "width", JS_NewInt32(ctx, g_xwin.width));
    JS_SetPropertyStr(ctx, obj, "height", JS_NewInt32(ctx, g_xwin.height));
    return obj;
}

void tjs__mod_xwin_init(JSContext *ctx, JSValue ns) {
    /* Window state belongs to the main JS event loop. Workers run on
     * separate threads and must not race on the global canvas. */
    if (((TJSRuntime *)JS_GetContextOpaque(ctx))->is_worker)
        return;
    JSValue obj = JS_NewObject(ctx);

    JS_SetPropertyStr(ctx, obj, "open", JS_NewCFunction(ctx, tjs_xwin_open, "open", 3));
    JS_SetPropertyStr(ctx, obj, "clear", JS_NewCFunction(ctx, tjs_xwin_clear, "clear", 1));
    JS_SetPropertyStr(ctx, obj, "fillRect", JS_NewCFunction(ctx, tjs_xwin_fill_rect, "fillRect", 5));
    JS_SetPropertyStr(ctx, obj, "pixel", JS_NewCFunction(ctx, tjs_xwin_pixel, "pixel", 3));
    JS_SetPropertyStr(ctx, obj, "focus", JS_NewCFunction(ctx, tjs_xwin_focus, "focus", 0));
    JS_SetPropertyStr(ctx, obj, "present", JS_NewCFunction(ctx, tjs_xwin_present, "present", 0));
    JS_SetPropertyStr(ctx, obj, "poll", JS_NewCFunction(ctx, tjs_xwin_poll, "poll", 0));
    JS_SetPropertyStr(ctx, obj, "close", JS_NewCFunction(ctx, tjs_xwin_close, "close", 0));
    JS_SetPropertyStr(ctx, obj, "size", JS_NewCFunction(ctx, tjs_xwin_size, "size", 0));
    JS_SetPropertyStr(ctx, ns, "xwin", obj);

    /* Native modules live on the internal core namespace, which user code
     * cannot import.  Publish a copy as a global so a plain script can use
     * it without rebuilding the JS bundles. */
    JSValue global = JS_GetGlobalObject(ctx);
    JS_SetPropertyStr(ctx, global, "tjsXwin", JS_DupValue(ctx, obj));
    JS_FreeValue(ctx, global);
}
