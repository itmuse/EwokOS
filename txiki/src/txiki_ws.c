/*
 * tjs:internal/core WebSocket for EwokOS.
 *
 * RFC 6455 client over the transport in txiki_net.c.  The connection runs on
 * a dedicated thread: it owns the socket and the receive loop, and sends are
 * queued on the JS loop thread and flushed by that worker.  Incoming events
 * are marshalled back with uv_async.
 *
 * There is no extension negotiation (no permessage-deflate), and wss:// uses
 * wolfSSL with the same CA handling as HttpClient.
 */

#include "private.h"
#include "txiki_net.h"
#include "mem.h"
#include "utils.h"

#include <poll.h>
#include <stdatomic.h>
#include <strings.h>
#include <stdlib.h>
#include <string.h>

#include <wolfssl/wolfcrypt/settings.h>
#include <wolfssl/wolfcrypt/sha.h>
#include <wolfssl/wolfcrypt/coding.h>

#define WS_MAX_MESSAGE (16u * 1024u * 1024u)
#define WS_HANDSHAKE_TIMEOUT_MS 15000
#define WS_POLL_SLICE_MS 20
#define WS_CLOSE_WAIT_MS 1000

enum { WS_CALLBACK_CLOSE = 0, WS_CALLBACK_ERROR, WS_CALLBACK_MESSAGE, WS_CALLBACK_OPEN, WS_CALLBACK_MAX };

typedef struct WsOut {
    struct WsOut *next;
    uint8_t opcode;
    uint8_t *data;
    size_t len;
} WsOut;

typedef struct TJSWs {
    JSContext *ctx;
    JSValue callbacks[WS_CALLBACK_MAX];
    TJSHandlePin pin;

    uv_async_t async;
    bool async_closing;
    bool async_closed;
    bool finalized;
    bool detached;

    uv_thread_t thread;
    bool thread_started;
    bool joined;

    tjs_net_queue events;
    atomic_bool aborted;

    char *url;
    tjs_net_url parsed;
    char *protocols;
    char **hdr_names;
    char **hdr_values;
    size_t nhdrs;
    char *ca_path;

    uv_mutex_t tx_lock;
    WsOut *tx_head;
    WsOut *tx_tail;
    size_t buffered;
    bool close_requested;
    int close_code;
    char close_reason[124];

    bool sent;
    bool completed;
    char protocol[256];
} TJSWs;

static TJSWs *tjs_ws_get(JSContext *ctx, JSValue obj) {
    return JS_GetOpaque2(ctx, obj, tjs__class_id(ctx, TJS_CLASS_WS));
}

static void ws_async_close_cb(uv_handle_t *handle);

static void ws_maybe_close(TJSWs *w) {
    if (!w->async_closing) {
        w->async_closing = true;
        uv_close((uv_handle_t *)&w->async, ws_async_close_cb);
    }
}

static void ws_out_free(WsOut *out) {
    if (out == NULL)
        return;
    tjs__free(out->data);
    tjs__free(out);
}

static void ws_free(TJSWs *w) {
    tjs__free(w->url);
    tjs_net_url_free(&w->parsed);
    tjs__free(w->protocols);
    for (size_t i = 0; i < w->nhdrs; i++) {
        tjs__free(w->hdr_names[i]);
        tjs__free(w->hdr_values[i]);
    }
    tjs__free(w->hdr_names);
    tjs__free(w->hdr_values);
    tjs__free(w->ca_path);
    {
        WsOut *out = w->tx_head;
        while (out != NULL) {
            WsOut *next = out->next;
            ws_out_free(out);
            out = next;
        }
    }
    uv_mutex_destroy(&w->tx_lock);
    tjs_net_queue_free(&w->events);
    tjs__free(w);
}

static void ws_async_close_cb(uv_handle_t *handle) {
    TJSWs *w = handle->data;
    w->async_closed = true;
    if (w->thread_started && !w->joined) {
        atomic_store(&w->aborted, true);
        uv_thread_join(&w->thread);
        w->joined = true;
    }
    if (w->finalized)
        ws_free(w);
}

static void ws_finalizer(JSRuntime *rt, JSValue val) {
    TJSWs *w = JS_GetOpaque(val, tjs__class_id_rt(rt, TJS_CLASS_WS));
    if (w == NULL)
        return;

    CHECK(JS_IsUndefined(w->pin.obj));
    for (int i = 0; i < WS_CALLBACK_MAX; i++) {
        JS_FreeValueRT(rt, w->callbacks[i]);
        w->callbacks[i] = JS_UNDEFINED;
    }

    w->finalized = true;
    if (w->async_closed) {
        ws_free(w);
    } else {
        if (w->thread_started && !w->joined) {
            atomic_store(&w->aborted, true);
            uv_thread_join(&w->thread);
            w->joined = true;
        }
        ws_maybe_close(w);
    }
}

static void ws_mark(JSRuntime *rt, JSValue val, JS_MarkFunc *mark_func) {
    TJSWs *w = JS_GetOpaque(val, tjs__class_id_rt(rt, TJS_CLASS_WS));
    if (w == NULL)
        return;
    for (int i = 0; i < WS_CALLBACK_MAX; i++)
        JS_MarkValue(rt, w->callbacks[i], mark_func);
}

static JSClassDef tjs_ws_class = {
    "WebSocket",
    .finalizer = ws_finalizer,
    .gc_mark = ws_mark,
};

static void ws_detach(TJSHandlePin *pin) {
    TJSWs *w = list_entry(pin, TJSWs, pin);
    w->detached = true;
    if (w->thread_started && !w->joined) {
        atomic_store(&w->aborted, true);
        uv_thread_join(&w->thread);
        w->joined = true;
    }
    if (!w->async_closed)
        ws_maybe_close(w);
}

/* ------------------------------------------------------------------ */
/* Worker helpers                                                      */
/* ------------------------------------------------------------------ */

static void ws_push_error(TJSWs *w, const char *reason) {
    tjs_net_ev *ev = tjs_net_ev_str(TJS_NET_EV_ERROR, reason ? reason : "", NULL);
    tjs_net_queue_push(&w->events, ev);
    uv_async_send(&w->async);
}

static void ws_push_close(TJSWs *w, int code, const char *reason) {
    tjs_net_ev *ev = tjs_net_ev_str(TJS_NET_EV_CLOSE, reason ? reason : "", NULL);
    if (ev != NULL)
        ev->code = code;
    tjs_net_queue_push(&w->events, ev);
    uv_async_send(&w->async);
}

static int ws_read_exact(tjs_net_conn *conn, uint8_t *buf, size_t len,
                         char *err, size_t errlen) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = tjs_net_read(conn, buf + off, len - off, err, errlen);
        if (n > 0) {
            off += (size_t)n;
            continue;
        }
        if (n == 0) {
            snprintf(err, errlen, "connection closed");
            return -1;
        }
        return (int)n; /* -2 abort / -3 timeout / -1 error */
    }
    return 0;
}

/* Polls the raw socket (or wolfSSL's decrypted buffer).  Returns 1 readable,
 * 0 timeout, <0 transport error. */
static int ws_readable(tjs_net_conn *conn, int timeout_ms) {
    if (conn->tls && wolfSSL_pending(conn->ssl) > 0)
        return 1;

    struct pollfd pfd;
    pfd.fd = conn->fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int r = poll(&pfd, 1, timeout_ms);
    if (r > 0)
        return 1;
    if (r == 0)
        return 0;
    if (errno == EINTR)
        return 0;
    return -1;
}

static int ws_read_line(tjs_net_conn *conn, char *out, size_t cap,
                        char *err, size_t errlen) {
    size_t used = 0;
    for (;;) {
        uint8_t c;
        ssize_t n = tjs_net_read(conn, &c, 1, err, errlen);
        if (n <= 0) {
            if (n == 0)
                snprintf(err, errlen, "connection closed");
            return n == 0 ? -1 : (int)n;
        }
        if (c == '\n')
            break;
        if (used + 1 < cap)
            out[used++] = (char)c;
    }
    if (used > 0 && out[used - 1] == '\r')
        used--;
    out[used] = '\0';
    return 0;
}

static int ws_base64(const uint8_t *in, size_t in_len, char *out, size_t out_cap) {
    word32 out_len = (word32)out_cap;
    if (Base64_Encode_NoNl(in, (word32)in_len, (byte *)out, &out_len) != 0)
        return -1;
    out[out_len] = '\0';
    return 0;
}

static void ws_frame_header(uint8_t *hdr, size_t *hlen, uint8_t opcode,
                            size_t len, uint8_t mask[4]) {
    size_t n = 0;
    hdr[n++] = (uint8_t)(0x80 | opcode);
    if (len < 126) {
        hdr[n++] = (uint8_t)(0x80 | len);
    } else if (len <= 0xffff) {
        hdr[n++] = 0x80 | 126;
        hdr[n++] = (uint8_t)(len >> 8);
        hdr[n++] = (uint8_t)len;
    } else {
        hdr[n++] = 0x80 | 127;
        for (int i = 7; i >= 0; i--)
            hdr[n++] = (uint8_t)((uint64_t)len >> (i * 8));
    }
    uint32_t r = tjs_net_random_u32();
    mask[0] = (uint8_t)r;
    mask[1] = (uint8_t)(r >> 8);
    mask[2] = (uint8_t)(r >> 16);
    mask[3] = (uint8_t)(r >> 24);
    memcpy(hdr + n, mask, 4);
    n += 4;
    *hlen = n;
}

static int ws_send_frame(tjs_net_conn *conn, uint8_t opcode,
                         const uint8_t *payload, size_t len,
                         char *err, size_t errlen) {
    uint8_t hdr[14];
    uint8_t mask[4];
    size_t hlen;
    ws_frame_header(hdr, &hlen, opcode, len, mask);

    uint8_t *frame = tjs__malloc(hlen + len);
    if (frame == NULL) {
        snprintf(err, errlen, "out of memory");
        return -1;
    }
    memcpy(frame, hdr, hlen);
    for (size_t i = 0; i < len; i++)
        frame[hlen + i] = payload[i] ^ mask[i & 3];

    int r = (int)tjs_net_write(conn, frame, hlen + len, err, errlen);
    tjs__free(frame);
    return r < 0 ? r : 0;
}

static int ws_flush_tx(TJSWs *w, tjs_net_conn *conn, char *err, size_t errlen) {
    for (;;) {
        uv_mutex_lock(&w->tx_lock);
        WsOut *out = w->tx_head;
        if (out != NULL) {
            w->tx_head = out->next;
            if (w->tx_head == NULL)
                w->tx_tail = NULL;
            w->buffered -= out->len;
        }
        uv_mutex_unlock(&w->tx_lock);

        if (out == NULL)
            return 0;

        int r = ws_send_frame(conn, out->opcode, out->data, out->len,
                              err, errlen);
        ws_out_free(out);
        if (r < 0)
            return r;
    }
}

/* Reads one frame.  Returns 1 on a data message (out set), 0 on a control
 * frame handled internally, <0 on error.  The fin/opcode state describes
 * the frame. */
static int ws_read_frame(tjs_net_conn *conn, tjs_net_buf *frag,
                         uint8_t *msg_opcode, bool *msg_complete,
                         int *close_code, char *close_reason,
                         size_t close_reason_cap, char *err, size_t errlen) {
    uint8_t hdr[2];
    int r = ws_read_exact(conn, hdr, 2, err, errlen);
    if (r != 0)
        return r;

    bool fin = (hdr[0] & 0x80) != 0;
    uint8_t opcode = hdr[0] & 0x0f;
    bool masked = (hdr[1] & 0x80) != 0;
    uint64_t len = hdr[1] & 0x7f;

    if (len == 126) {
        uint8_t ext[2];
        r = ws_read_exact(conn, ext, 2, err, errlen);
        if (r != 0)
            return r;
        len = ((uint64_t)ext[0] << 8) | ext[1];
    } else if (len == 127) {
        uint8_t ext[8];
        r = ws_read_exact(conn, ext, 8, err, errlen);
        if (r != 0)
            return r;
        len = 0;
        for (int i = 0; i < 8; i++)
            len = (len << 8) | ext[i];
    }

    if (len > WS_MAX_MESSAGE) {
        snprintf(err, errlen, "frame too large");
        return -1;
    }

    uint8_t mask[4] = { 0, 0, 0, 0 };
    if (masked) {
        r = ws_read_exact(conn, mask, 4, err, errlen);
        if (r != 0)
            return r;
    }

    uint8_t *payload = tjs__malloc((size_t)len + 1);
    if (payload == NULL) {
        snprintf(err, errlen, "out of memory");
        return -1;
    }
    if (len > 0) {
        r = ws_read_exact(conn, payload, (size_t)len, err, errlen);
        if (r != 0) {
            tjs__free(payload);
            return r;
        }
        if (masked) {
            for (size_t i = 0; i < (size_t)len; i++)
                payload[i] ^= mask[i & 3];
        }
    }
    payload[len] = 0;

    switch (opcode) {
    case 0x8: /* close */
        if (len >= 2)
            *close_code = ((int)payload[0] << 8) | payload[1];
        else
            *close_code = 1005;
        {
            size_t rl = len > 2 ? (size_t)len - 2 : 0;
            if (rl >= close_reason_cap)
                rl = close_reason_cap - 1;
            if (rl > 0)
                memcpy(close_reason, payload + 2, rl);
            close_reason[rl] = '\0';
        }
        tjs__free(payload);
        return 2; /* peer close */

    case 0x9: /* ping */
        if (ws_send_frame(conn, 0xA, payload, (size_t)len, err, errlen) < 0) {
            tjs__free(payload);
            return -1;
        }
        tjs__free(payload);
        return 0;

    case 0xA: /* pong */
        tjs__free(payload);
        return 0;

    case 0x1:
    case 0x2:
    case 0x0:
        if (opcode != 0x0) {
            if (frag->len != 0)
                frag->len = 0;
            *msg_opcode = opcode;
        }
        if (frag->len + (size_t)len > WS_MAX_MESSAGE ||
            tjs_net_buf_append(frag, payload, (size_t)len) != 0) {
            tjs__free(payload);
            snprintf(err, errlen, "message too large");
            return -1;
        }
        tjs__free(payload);
        *msg_complete = fin;
        return fin ? 1 : 0;

    default:
        tjs__free(payload);
        snprintf(err, errlen, "unknown WebSocket opcode %u", opcode);
        return -1;
    }
}

/* Build and send the opening handshake; returns 0 and fills w->protocol. */
static int ws_handshake(TJSWs *w, tjs_net_conn *conn, char *err, size_t errlen) {
    uint8_t key_raw[16];
    for (size_t i = 0; i < sizeof(key_raw); i += 4) {
        uint32_t r = tjs_net_random_u32();
        memcpy(key_raw + i, &r, 4);
    }
    char key[64];
    if (ws_base64(key_raw, sizeof(key_raw), key, sizeof(key)) != 0) {
        snprintf(err, errlen, "cannot encode handshake key");
        return -1;
    }

    tjs_net_buf req;
    tjs_net_buf_init(&req);
    bool ok = true;
    ok = ok && tjs_net_buf_printf(&req, "GET %s HTTP/1.1\r\n", w->parsed.path) == 0;
    if ((w->parsed.tls && w->parsed.port != 443) ||
        (!w->parsed.tls && w->parsed.port != 80))
        ok = ok && tjs_net_buf_printf(&req, "Host: %s:%d\r\n",
                                      w->parsed.host, w->parsed.port) == 0;
    else
        ok = ok && tjs_net_buf_printf(&req, "Host: %s\r\n", w->parsed.host) == 0;
    ok = ok && tjs_net_buf_append_str(&req, "Upgrade: websocket\r\n") == 0;
    ok = ok && tjs_net_buf_append_str(&req, "Connection: Upgrade\r\n") == 0;
    ok = ok && tjs_net_buf_printf(&req, "Sec-WebSocket-Key: %s\r\n", key) == 0;
    ok = ok && tjs_net_buf_append_str(&req, "Sec-WebSocket-Version: 13\r\n") == 0;
    if (w->protocols != NULL && w->protocols[0] != '\0')
        ok = ok && tjs_net_buf_printf(&req, "Sec-WebSocket-Protocol: %s\r\n",
                                      w->protocols) == 0;
    for (size_t i = 0; ok && i < w->nhdrs; i++) {
        /* ws.js hands lws-style names with the trailing colon attached. */
        size_t nl = strlen(w->hdr_names[i]);
        if (nl > 0 && w->hdr_names[i][nl - 1] == ':')
            ok = tjs_net_buf_printf(&req, "%s %s\r\n",
                                    w->hdr_names[i], w->hdr_values[i]) == 0;
        else
            ok = tjs_net_buf_printf(&req, "%s: %s\r\n",
                                    w->hdr_names[i], w->hdr_values[i]) == 0;
    }
    ok = ok && tjs_net_buf_append_str(&req, "\r\n") == 0;
    if (!ok) {
        tjs_net_buf_free(&req);
        snprintf(err, errlen, "out of memory");
        return -1;
    }

    int wr = (int)tjs_net_write(conn, req.data, req.len, err, errlen);
    tjs_net_buf_free(&req);
    if (wr < 0)
        return wr;

    char line[2048];
    int r = ws_read_line(conn, line, sizeof(line), err, errlen);
    if (r != 0)
        return r;
    int status = 0;
    if (strncmp(line, "HTTP/", 5) == 0) {
        const char *sp = strchr(line, ' ');
        if (sp != NULL)
            status = (int)strtol(sp + 1, NULL, 10);
    }
    if (status != 101) {
        snprintf(err, errlen, "server refused WebSocket upgrade: %.150s", line);
        return -1;
    }

    char accept[128] = {0};
    w->protocol[0] = '\0';
    for (;;) {
        r = ws_read_line(conn, line, sizeof(line), err, errlen);
        if (r != 0)
            return r;
        if (line[0] == '\0')
            break;
        if (strncasecmp(line, "Sec-WebSocket-Accept:", 21) == 0) {
            const char *v = line + 21;
            while (*v == ' ')
                v++;
            snprintf(accept, sizeof(accept), "%.120s", v);
        } else if (strncasecmp(line, "Sec-WebSocket-Protocol:", 23) == 0) {
            const char *v = line + 23;
            while (*v == ' ')
                v++;
            snprintf(w->protocol, sizeof(w->protocol), "%.250s", v);
        }
    }

    /* RFC 6455: SHA1(key + GUID), base64. */
    static const char guid[] = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    char concat[128];
    snprintf(concat, sizeof(concat), "%s%s", key, guid);
    uint8_t digest[20];
    if (wc_ShaHash((const byte *)concat, (word32)strlen(concat), digest) != 0) {
        snprintf(err, errlen, "SHA1 failed");
        return -1;
    }
    char expected[64];
    if (ws_base64(digest, sizeof(digest), expected, sizeof(expected)) != 0) {
        snprintf(err, errlen, "cannot encode accept value");
        return -1;
    }
    if (strcmp(accept, expected) != 0) {
        snprintf(err, errlen, "bad Sec-WebSocket-Accept");
        return -1;
    }

    return 0;
}

static void ws_worker(TJSWs *w) {
    tjs_net_conn conn;
    char err[192] = {0};
    tjs_net_buf frag;
    int peer_code = 1006;
    char peer_reason[124] = {0};
    tjs_net_buf_init(&frag);

    int r = tjs_net_connect(&conn, w->parsed.host, w->parsed.port,
                            w->parsed.tls, false, w->ca_path, &w->aborted,
                            WS_HANDSHAKE_TIMEOUT_MS, err, sizeof(err));
    if (r != 0) {
        ws_push_error(w, err);
        ws_push_close(w, 1006, "");
        goto out;
    }

    r = ws_handshake(w, &conn, err, sizeof(err));
    if (r != 0) {
        ws_push_error(w, err);
        ws_push_close(w, 1006, "");
        goto out;
    }

    /* Handshake done: reads are now unbounded. */
    conn.deadline_ms = 0;
    conn.timeout_ms = 0;

    {
        tjs_net_ev *ev = tjs_net_ev_str(TJS_NET_EV_OPEN, w->protocol, NULL);
        if (ev != NULL)
            ev->code = 0;
        tjs_net_queue_push(&w->events, ev);
        uv_async_send(&w->async);
    }

    bool close_sent = false;
    uint64_t close_deadline = 0;
    uint8_t msg_opcode = 0;
    int our_close_code = 1000;
    char our_close_reason[124] = {0};

    for (;;) {
        if (atomic_load(&w->aborted)) {
            snprintf(err, sizeof(err), "aborted");
            break;
        }

        /* Flush queued outgoing frames even when the peer is silent. */
        r = ws_flush_tx(w, &conn, err, sizeof(err));
        if (r < 0)
            break;

        uv_mutex_lock(&w->tx_lock);
        bool want_close = w->close_requested;
        int want_code = w->close_code;
        char want_reason[124];
        memcpy(want_reason, w->close_reason, sizeof(want_reason));
        if (want_close)
            w->close_requested = false;
        uv_mutex_unlock(&w->tx_lock);

        if (want_close && !close_sent) {
            /* close payload: 2-byte code + UTF-8 reason */
            size_t rlen = strlen(want_reason);
            uint8_t payload[2 + 124];
            payload[0] = (uint8_t)(want_code >> 8);
            payload[1] = (uint8_t)want_code;
            memcpy(payload + 2, want_reason, rlen);
            r = ws_send_frame(&conn, 0x8, payload, 2 + rlen,
                              err, sizeof(err));
            if (r < 0)
                break;
            close_sent = true;
            close_deadline = tjs_net_now_ms() + WS_CLOSE_WAIT_MS;
            our_close_code = want_code;
            snprintf(our_close_reason, sizeof(our_close_reason), "%s",
                     want_reason);
        }

        if (close_sent && tjs_net_now_ms() >= close_deadline) {
            /* Peer never answered the close frame; report our code. */
            peer_code = our_close_code;
            snprintf(peer_reason, sizeof(peer_reason), "%s", our_close_reason);
            goto out;
        }

        int ready = ws_readable(&conn, WS_POLL_SLICE_MS);
        if (ready < 0) {
            snprintf(err, sizeof(err), "poll failed");
            break;
        }
        if (ready == 0)
            continue;

        bool complete = false;
        int frame = ws_read_frame(&conn, &frag, &msg_opcode, &complete,
                                  &peer_code, peer_reason,
                                  sizeof(peer_reason), err, sizeof(err));
        if (frame < 0 && close_sent) {
            /* We asked to close and the peer closed the transport without a
             * close frame: report our own close code, not an abnormal 1006. */
            peer_code = our_close_code;
            snprintf(peer_reason, sizeof(peer_reason), "%s", our_close_reason);
            goto out;
        }
        if (frame == 2) {
            /* Peer close: echo if we have not already sent our close. */
            if (!close_sent) {
                uint8_t payload[2] = { (uint8_t)(peer_code >> 8),
                                       (uint8_t)peer_code };
                (void)ws_send_frame(&conn, 0x8, payload, 2, err, sizeof(err));
            }
            goto out;
        }
        if (frame < 0)
            break;

        if (frame == 1) {
            if (msg_opcode == 0x1)
                tjs_net_queue_data(&w->events, TJS_NET_EV_TEXT,
                                   frag.data, frag.len);
            else
                tjs_net_queue_data(&w->events, TJS_NET_EV_BINARY,
                                   frag.data, frag.len);
            uv_async_send(&w->async);
            frag.len = 0;
        }
    }

    ws_push_error(w, err);
    peer_code = 1006;

out:
    if (peer_code == 1006)
        ws_push_close(w, 1006, "");
    else
        ws_push_close(w, peer_code, peer_reason);
    tjs_net_close(&conn);
    tjs_net_buf_free(&frag);
}

/* ------------------------------------------------------------------ */
/* Loop-thread delivery                                                */
/* ------------------------------------------------------------------ */

static void ws_call(TJSWs *w, int cb, int argc, JSValue *argv) {
    if (!JS_IsFunction(w->ctx, w->callbacks[cb]))
        return;
    tjs_call_handler(w->ctx, w->callbacks[cb], argc, argv);
}

static void ws_async_cb(uv_async_t *handle) {
    TJSWs *w = handle->data;
    tjs_net_ev *ev = tjs_net_queue_take_all(&w->events);

    while (ev != NULL) {
        tjs_net_ev *next = ev->next;
        if (!w->detached) {
            switch (ev->type) {
            case TJS_NET_EV_OPEN: {
                JSValue arg = JS_NewString(w->ctx, ev->a ? ev->a : "");
                ws_call(w, WS_CALLBACK_OPEN, 1, &arg);
                JS_FreeValue(w->ctx, arg);
                break;
            }
            case TJS_NET_EV_TEXT: {
                static const uint8_t empty = 0;
                const void *data = ev->data ? (const void *)ev->data : &empty;
                JSValue arg = JS_NewStringLen(w->ctx, data, ev->len);
                ws_call(w, WS_CALLBACK_MESSAGE, 1, &arg);
                JS_FreeValue(w->ctx, arg);
                break;
            }
            case TJS_NET_EV_BINARY: {
                static const uint8_t empty = 0;
                const void *data = ev->data ? (const void *)ev->data : &empty;
                JSValue arg = JS_NewArrayBufferCopy(w->ctx, data, ev->len);
                ws_call(w, WS_CALLBACK_MESSAGE, 1, &arg);
                JS_FreeValue(w->ctx, arg);
                break;
            }
            case TJS_NET_EV_ERROR: {
                JSValue arg = JS_NewString(w->ctx, ev->a ? ev->a : "");
                ws_call(w, WS_CALLBACK_ERROR, 1, &arg);
                JS_FreeValue(w->ctx, arg);
                break;
            }
            case TJS_NET_EV_CLOSE: {
                if (!w->completed) {
                    JSValue args[2] = {
                        JS_NewInt32(w->ctx, ev->code),
                        JS_NewString(w->ctx, ev->a ? ev->a : ""),
                    };
                    ws_call(w, WS_CALLBACK_CLOSE, 2, args);
                    JS_FreeValue(w->ctx, args[0]);
                    JS_FreeValue(w->ctx, args[1]);

                    w->completed = true;
                    if (w->thread_started && !w->joined) {
                        uv_thread_join(&w->thread);
                        w->joined = true;
                    }
                    tjs__handle_unpin(w->ctx, &w->pin);
                    ws_maybe_close(w);
                }
                break;
            }
            default:
                break;
            }
        }
        tjs_net_ev_free(ev);
        ev = next;
        if (w->completed)
            break;
    }

    while (ev != NULL) {
        tjs_net_ev *next = ev->next;
        tjs_net_ev_free(ev);
        ev = next;
    }
}

/* ------------------------------------------------------------------ */
/* JS API                                                              */
/* ------------------------------------------------------------------ */

static JSValue tjs_ws_constructor(JSContext *ctx, JSValue new_target,
                                  int argc, JSValue *argv) {
    (void)new_target;

    JSValue obj = JS_NewObjectClass(ctx, tjs__class_id(ctx, TJS_CLASS_WS));
    if (JS_IsException(obj))
        return obj;

    TJSWs *w = tjs__mallocz(sizeof(*w));
    if (w == NULL) {
        JS_FreeValue(ctx, obj);
        return JS_ThrowOutOfMemory(ctx);
    }

    w->ctx = ctx;
    w->pin.obj = JS_UNDEFINED;
    w->pin.detach = ws_detach;
    for (int i = 0; i < WS_CALLBACK_MAX; i++)
        w->callbacks[i] = JS_UNDEFINED;
    tjs_net_queue_init(&w->events);
    uv_mutex_init(&w->tx_lock);
    atomic_init(&w->aborted, false);
    w->close_code = 1000;
    uv_async_init(tjs_get_loop(ctx), &w->async, ws_async_cb);
    w->async.data = w;

    const char *url = JS_ToCString(ctx, argv[0]);
    if (url == NULL) {
        /* The wrapper already validated the URL; treat as an error. */
        JS_SetOpaque(obj, w);
        return JS_EXCEPTION;
    }
    w->url = tjs__strdup(url);
    JS_FreeCString(ctx, url);
    if (w->url == NULL || tjs_net_url_parse(w->url, &w->parsed) != 0) {
        JS_SetOpaque(obj, w);
        JS_FreeValue(ctx, obj);
        return JS_ThrowTypeError(ctx, "invalid WebSocket URL");
    }

    if (argc > 1 && !JS_IsNull(argv[1]) && !JS_IsUndefined(argv[1])) {
        const char *protocols = JS_ToCString(ctx, argv[1]);
        if (protocols != NULL) {
            w->protocols = tjs__strdup(protocols);
            JS_FreeCString(ctx, protocols);
        }
    }

    if (argc > 3 && JS_IsArray(argv[2]) && JS_IsArray(argv[3])) {
        JSValue lenv = JS_GetPropertyStr(ctx, argv[2], "length");
        uint32_t n = 0;
        if (!JS_IsException(lenv))
            (void)JS_ToUint32(ctx, &n, lenv);
        JS_FreeValue(ctx, lenv);
        if (n > 64)
            n = 64;
        if (n > 0) {
            w->hdr_names = tjs__calloc(n, sizeof(char *));
            w->hdr_values = tjs__calloc(n, sizeof(char *));
            if (w->hdr_names != NULL && w->hdr_values != NULL) {
                for (uint32_t i = 0; i < n; i++) {
                    JSValue nv = JS_GetPropertyUint32(ctx, argv[2], i);
                    JSValue vv = JS_GetPropertyUint32(ctx, argv[3], i);
                    const char *ns = JS_ToCString(ctx, nv);
                    const char *vs = JS_ToCString(ctx, vv);
                    if (ns != NULL && vs != NULL) {
                        w->hdr_names[w->nhdrs] = tjs__strdup(ns);
                        w->hdr_values[w->nhdrs] = tjs__strdup(vs);
                        if (w->hdr_names[w->nhdrs] != NULL &&
                            w->hdr_values[w->nhdrs] != NULL)
                            w->nhdrs++;
                    }
                    JS_FreeCString(ctx, ns);
                    JS_FreeCString(ctx, vs);
                    JS_FreeValue(ctx, nv);
                    JS_FreeValue(ctx, vv);
                }
            }
        }
    }

    const char *ca = TJS_GetRuntime(ctx)->lws.ca_bundle_path;
    if (ca != NULL)
        w->ca_path = tjs__strdup(ca);

    JS_SetOpaque(obj, w);
    tjs__handle_pin(ctx, &w->pin, obj);
    w->sent = true;

    tjs_net_global_init();
    if (uv_thread_create(&w->thread, (uv_thread_cb)ws_worker, w) != 0) {
        w->sent = false;
        tjs__handle_unpin(ctx, &w->pin);
        return JS_ThrowPlainError(ctx, "Connection failed");
    }
    w->thread_started = true;

    return obj;
}

static JSValue ws_callback_get(JSContext *ctx, JSValue this_val, int magic) {
    TJSWs *w = tjs_ws_get(ctx, this_val);
    if (w == NULL)
        return JS_EXCEPTION;
    return JS_DupValue(ctx, w->callbacks[magic]);
}

static JSValue ws_callback_set(JSContext *ctx, JSValue this_val, JSValue value,
                               int magic) {
    TJSWs *w = tjs_ws_get(ctx, this_val);
    if (w == NULL)
        return JS_EXCEPTION;
    if (JS_IsFunction(ctx, value) || JS_IsUndefined(value) || JS_IsNull(value)) {
        JS_FreeValue(ctx, w->callbacks[magic]);
        w->callbacks[magic] = JS_DupValue(ctx, value);
    }
    return JS_UNDEFINED;
}

static void ws_queue_write(TJSWs *w, uint8_t opcode, const uint8_t *data,
                           size_t len) {
    if (w->completed)
        return;
    WsOut *out = tjs__mallocz(sizeof(*out));
    if (out == NULL)
        return;
    out->data = tjs__malloc(len ? len : 1);
    if (out->data == NULL) {
        tjs__free(out);
        return;
    }
    if (len > 0)
        memcpy(out->data, data, len);
    out->len = len;
    out->opcode = opcode;

    uv_mutex_lock(&w->tx_lock);
    if (w->tx_tail != NULL)
        w->tx_tail->next = out;
    else
        w->tx_head = out;
    w->tx_tail = out;
    w->buffered += len;
    uv_mutex_unlock(&w->tx_lock);
}

static JSValue ws_send_text(JSContext *ctx, JSValue this_val, int argc,
                            JSValue *argv) {
    (void)argc;
    TJSWs *w = tjs_ws_get(ctx, this_val);
    if (w == NULL)
        return JS_EXCEPTION;
    size_t len = 0;
    const char *text = JS_ToCStringLen(ctx, &len, argv[0]);
    if (text == NULL)
        return JS_EXCEPTION;
    ws_queue_write(w, 0x1, (const uint8_t *)text, len);
    JS_FreeCString(ctx, text);
    return JS_UNDEFINED;
}

static JSValue ws_send_binary(JSContext *ctx, JSValue this_val, int argc,
                              JSValue *argv) {
    TJSWs *w = tjs_ws_get(ctx, this_val);
    if (w == NULL)
        return JS_EXCEPTION;

    size_t size = 0;
    uint8_t *buf = JS_GetArrayBuffer(ctx, &size, argv[0]);
    if (buf == NULL)
        return JS_EXCEPTION;

    uint64_t off = 0;
    if (argc > 1 && !JS_IsUndefined(argv[1])) {
        if (JS_ToIndex(ctx, &off, argv[1]))
            return JS_EXCEPTION;
    }
    if (off > size)
        return JS_ThrowRangeError(ctx, "Invalid offset");
    uint64_t blen = size - off;
    if (argc > 2 && !JS_IsUndefined(argv[2])) {
        if (JS_ToIndex(ctx, &blen, argv[2]))
            return JS_EXCEPTION;
        if (blen > size - off)
            blen = size - off;
    }

    ws_queue_write(w, 0x2, buf + off, (size_t)blen);
    return JS_UNDEFINED;
}

static JSValue ws_close(JSContext *ctx, JSValue this_val, int argc,
                        JSValue *argv) {
    TJSWs *w = tjs_ws_get(ctx, this_val);
    if (w == NULL)
        return JS_EXCEPTION;

    int32_t code = 1000;
    if (argc > 0 && !JS_IsUndefined(argv[0]))
        (void)JS_ToInt32(ctx, &code, argv[0]);
    const char *reason = "";
    if (argc > 1 && !JS_IsUndefined(argv[1]))
        reason = JS_ToCString(ctx, argv[1]);

    uv_mutex_lock(&w->tx_lock);
    w->close_code = code;
    snprintf(w->close_reason, sizeof(w->close_reason), "%s", reason ? reason : "");
    w->close_requested = true;
    uv_mutex_unlock(&w->tx_lock);

    if (reason != NULL)
        JS_FreeCString(ctx, reason);
    return JS_UNDEFINED;
}

static JSValue ws_buffered_amount(JSContext *ctx, JSValue this_val) {
    TJSWs *w = tjs_ws_get(ctx, this_val);
    if (w == NULL)
        return JS_EXCEPTION;
    uv_mutex_lock(&w->tx_lock);
    size_t amount = w->buffered;
    uv_mutex_unlock(&w->tx_lock);
    return JS_NewInt64(ctx, (int64_t)amount);
}

static JSValue ws_extensions(JSContext *ctx, JSValue this_val) {
    (void)this_val;
    return JS_NewString(ctx, "");
}

static const JSCFunctionListEntry tjs_ws_proto_funcs[] = {
    JS_CGETSET_DEF("bufferedAmount", ws_buffered_amount, NULL),
    JS_CGETSET_DEF("extensions", ws_extensions, NULL),
    JS_CGETSET_MAGIC_DEF("onclose", ws_callback_get, ws_callback_set, WS_CALLBACK_CLOSE),
    JS_CGETSET_MAGIC_DEF("onerror", ws_callback_get, ws_callback_set, WS_CALLBACK_ERROR),
    JS_CGETSET_MAGIC_DEF("onmessage", ws_callback_get, ws_callback_set, WS_CALLBACK_MESSAGE),
    JS_CGETSET_MAGIC_DEF("onopen", ws_callback_get, ws_callback_set, WS_CALLBACK_OPEN),
    TJS_CFUNC_DEF("close", 2, ws_close),
    TJS_CFUNC_DEF("sendBinary", 3, ws_send_binary),
    TJS_CFUNC_DEF("sendText", 1, ws_send_text),
};

void tjs__mod_ws_init(JSContext *ctx, JSValue ns) {
    JSValue proto, obj;

    CHECK_EQ(tjs__class_register(ctx, TJS_CLASS_WS, &tjs_ws_class), 0);
    proto = JS_NewObject(ctx);
    JS_SetPropertyFunctionList(ctx, proto, tjs_ws_proto_funcs,
                               countof(tjs_ws_proto_funcs));
    JS_SetClassProto(ctx, tjs__class_id(ctx, TJS_CLASS_WS), proto);

    obj = JS_NewCFunction2(ctx, tjs_ws_constructor, "WebSocket", 4,
                           JS_CFUNC_constructor, 0);
    JS_DefinePropertyValueStr(ctx, ns, "WebSocket", obj, JS_PROP_C_W_E);
}
