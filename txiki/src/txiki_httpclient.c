/*
 * tjs:internal/core HttpClient for EwokOS.
 *
 * Implements the native client used by src/js/polyfills/http-client.js and
 * fetch(): HTTP/1.1 over a socket, optionally TLS through wolfSSL.  The
 * request runs on a dedicated thread; status/header/body callbacks are
 * queued and delivered on the loop thread.
 *
 * Deliberately not implemented yet: HTTP/2 and HTTP/3, connection pooling,
 * cookie persistence, request-body streaming (ReadableStream uploads).
 * Responses always use "Connection: close", which makes body framing simple
 * and keeps one request per connection.
 */

#include "private.h"
#include "txiki_net.h"
#include "mem.h"
#include "utils.h"

#include <miniz.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define HC_RX_CHUNK 16384
#define HC_MAX_HEADER_LINE 8192
#define HC_MAX_HEADERS 128

enum {
    HC_CALLBACK_STATUS = 0,
    HC_CALLBACK_URL,
    HC_CALLBACK_HEADER,
    HC_CALLBACK_HEADERSCOMPLETE,
    HC_CALLBACK_DATA,
    HC_CALLBACK_COMPLETE,
    HC_CALLBACK_DRAIN,
    HC_CALLBACK_MAX,
};

typedef struct {
    char *name;
    char *value;
} HCHeader;

typedef struct TJSHttpClient {
    JSContext *ctx;
    JSValue callbacks[HC_CALLBACK_MAX];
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

    bool sent;
    bool completed;
    bool streaming;
    bool allow_insecure;
    bool enable_cookies;
    int timeout_ms;

    char *method;
    char *url;
    char *ca_path;
    HCHeader headers[HC_MAX_HEADERS];
    size_t nheaders;

    uint8_t *req;
    size_t req_len;

    /* Streaming request body: buffered until sendData(null), then sent with
     * a Content-Length request.  The upload is not chunked on the wire. */
    uv_mutex_t body_lock;
    uv_cond_t body_cond;
    uint8_t *stream_body;
    size_t stream_len;
    size_t stream_cap;
    bool stream_done;

    tjs_net_url parsed;
} TJSHttpClient;

static TJSHttpClient *tjs_httpclient_get(JSContext *ctx, JSValue obj) {
    return JS_GetOpaque2(ctx, obj, tjs__class_id(ctx, TJS_CLASS_HTTPCLIENT));
}

static void hc_async_close_cb(uv_handle_t *handle);

static void hc_maybe_close(TJSHttpClient *h) {
    if (!h->async_closing) {
        h->async_closing = true;
        uv_close((uv_handle_t *)&h->async, hc_async_close_cb);
    }
}

static void hc_free(TJSHttpClient *h) {
    tjs__free(h->method);
    tjs__free(h->url);
    tjs__free(h->ca_path);
    for (size_t i = 0; i < h->nheaders; i++) {
        tjs__free(h->headers[i].name);
        tjs__free(h->headers[i].value);
    }
    tjs__free(h->req);
    uv_mutex_destroy(&h->body_lock);
    uv_cond_destroy(&h->body_cond);
    tjs__free(h->stream_body);
    tjs_net_url_free(&h->parsed);
    tjs_net_queue_free(&h->events);
    tjs__free(h);
}

static void hc_async_close_cb(uv_handle_t *handle) {
    TJSHttpClient *h = handle->data;
    h->async_closed = true;
    if (h->thread_started && !h->joined) {
        atomic_store(&h->aborted, true);
        uv_thread_join(&h->thread);
        h->joined = true;
    }
    if (h->finalized)
        hc_free(h);
}

static void hc_finalizer(JSRuntime *rt, JSValue val) {
    TJSHttpClient *h = JS_GetOpaque(val, tjs__class_id_rt(rt, TJS_CLASS_HTTPCLIENT));
    if (h == NULL)
        return;

    CHECK(JS_IsUndefined(h->pin.obj));

    for (int i = 0; i < HC_CALLBACK_MAX; i++) {
        JS_FreeValueRT(rt, h->callbacks[i]);
        h->callbacks[i] = JS_UNDEFINED;
    }

    h->finalized = true;
    if (h->async_closed) {
        hc_free(h);
    } else {
        if (h->thread_started && !h->joined) {
            atomic_store(&h->aborted, true);
            uv_thread_join(&h->thread);
            h->joined = true;
        }
        hc_maybe_close(h);
    }
}

static void hc_mark(JSRuntime *rt, JSValue val, JS_MarkFunc *mark_func) {
    TJSHttpClient *h = JS_GetOpaque(val, tjs__class_id_rt(rt, TJS_CLASS_HTTPCLIENT));
    if (h == NULL)
        return;
    for (int i = 0; i < HC_CALLBACK_MAX; i++)
        JS_MarkValue(rt, h->callbacks[i], mark_func);
}

static JSClassDef tjs_httpclient_class = {
    "HttpClient",
    .finalizer = hc_finalizer,
    .gc_mark = hc_mark,
};

static void hc_detach(TJSHandlePin *pin) {
    TJSHttpClient *h = list_entry(pin, TJSHttpClient, pin);
    h->detached = true;
    if (h->thread_started && !h->joined) {
        atomic_store(&h->aborted, true);
        uv_thread_join(&h->thread);
        h->joined = true;
    }
    if (!h->async_closed)
        hc_maybe_close(h);
}

/* ------------------------------------------------------------------ */
/* Worker                                                              */
/* ------------------------------------------------------------------ */

typedef struct {
    tjs_net_conn conn;
    uint8_t buf[HC_RX_CHUNK];
    size_t len;
    size_t pos;
    bool eof;
    char err[192];
} HCReader;

/* Incremental gzip/deflate response decoder.  gzip framing is parsed here
 * (RFC 1952); the deflate payload is then passed to miniz's raw inflater. */
typedef struct {
    bool enabled;
    bool gzip;
    bool header_done;
    bool started;
    /* HTTP "deflate" is specified as zlib-wrapped, but raw-deflate servers
     * exist in the wild.  Buffer up to two bytes to tell the formats apart. */
    bool deflate_probe;
    uint8_t probe[2];
    size_t probe_len;
    uint8_t hdr[1024];
    size_t hdr_len;
    mz_stream stream;
} HCInflater;

static void hc_inflater_init(HCInflater *inf, const char *encoding) {
    memset(inf, 0, sizeof(*inf));
    if (encoding == NULL || encoding[0] == '\0')
        return;
    if (strcasecmp(encoding, "gzip") == 0) {
        inf->enabled = true;
        inf->gzip = true;
    } else if (strcasecmp(encoding, "deflate") == 0) {
        inf->enabled = true;
        inf->deflate_probe = true;
    }
}

static void hc_inflater_free(HCInflater *inf) {
    if (inf->started) {
        mz_inflateEnd(&inf->stream);
        inf->started = false;
    }
}

/* 0 = need more bytes, <0 = bad header, >0 = header length. */
static int hc_gzip_header_size(const uint8_t *data, size_t len) {
    if (len < 10)
        return 0;
    if (data[0] != 0x1f || data[1] != 0x8b || data[2] != 0x08)
        return -1;

    size_t pos = 10;
    uint8_t flg = data[3];
    if (flg & 0x04) {
        if (len < pos + 2)
            return 0;
        uint16_t xlen = (uint16_t)data[pos] | ((uint16_t)data[pos + 1] << 8);
        pos += 2 + xlen;
        if (len < pos)
            return 0;
    }
    if (flg & 0x08) {
        while (pos < len && data[pos] != 0)
            pos++;
        if (pos >= len)
            return 0;
        pos++;
    }
    if (flg & 0x10) {
        while (pos < len && data[pos] != 0)
            pos++;
        if (pos >= len)
            return 0;
        pos++;
    }
    if (flg & 0x02) {
        if (len < pos + 2)
            return 0;
        pos += 2;
    }
    return (int)pos;
}

static int hc_inflate_run(TJSHttpClient *h, HCInflater *inf,
                          const uint8_t *data, size_t len) {
    inf->stream.next_in = data;
    inf->stream.avail_in = (unsigned int)len;

    for (;;) {
        uint8_t out[16384];
        inf->stream.next_out = out;
        inf->stream.avail_out = sizeof(out);

        int ret = mz_inflate(&inf->stream, MZ_SYNC_FLUSH);
        size_t produced = sizeof(out) - inf->stream.avail_out;
        if (produced > 0)
            tjs_net_queue_data(&h->events, TJS_NET_EV_DATA, out, produced);

        if (ret == MZ_STREAM_END)
            return 0;
        if (ret != MZ_OK && ret != MZ_BUF_ERROR)
            return -1;
        if (inf->stream.avail_in == 0 && produced == 0)
            return 0;
    }
}

static int hc_emit_body(TJSHttpClient *h, HCInflater *inf,
                        const uint8_t *data, size_t len) {
    if (!inf->enabled) {
        tjs_net_queue_data(&h->events, TJS_NET_EV_DATA, data, len);
        return 0;
    }

    if (inf->gzip && !inf->header_done) {
        if (inf->hdr_len + len > sizeof(inf->hdr))
            return -1;
        memcpy(inf->hdr + inf->hdr_len, data, len);
        inf->hdr_len += len;

        int hsize = hc_gzip_header_size(inf->hdr, inf->hdr_len);
        if (hsize == 0)
            return 0;
        if (hsize < 0)
            return -1;

        if (mz_inflateInit2(&inf->stream, -MZ_DEFAULT_WINDOW_BITS) != MZ_OK)
            return -1;
        inf->started = true;
        inf->header_done = true;

        if (inf->hdr_len > (size_t)hsize &&
            hc_inflate_run(h, inf, inf->hdr + hsize,
                           inf->hdr_len - (size_t)hsize) != 0)
            return -1;
        return 0;
    }

    if (!inf->started) {
        int window_bits = inf->gzip ? -MZ_DEFAULT_WINDOW_BITS
                                    : MZ_DEFAULT_WINDOW_BITS;
        size_t skip = 0;
        if (inf->deflate_probe) {
            size_t need = 2 - inf->probe_len;
            size_t take = len < need ? len : need;
            memcpy(inf->probe + inf->probe_len, data, take);
            inf->probe_len += take;
            if (inf->probe_len < 2)
                return 0;
            /* zlib header: CM=8 and the two-byte header is 31-aligned. */
            bool zlib = (inf->probe[0] & 0x0f) == 8 &&
                        ((((unsigned)inf->probe[0] << 8) | inf->probe[1]) % 31) == 0;
            window_bits = zlib ? MZ_DEFAULT_WINDOW_BITS
                               : -MZ_DEFAULT_WINDOW_BITS;
            skip = take;
        }
        if (mz_inflateInit2(&inf->stream, window_bits) != MZ_OK)
            return -1;
        inf->started = true;
        inf->header_done = true;
        if (inf->deflate_probe) {
            int rc = hc_inflate_run(h, inf, inf->probe, inf->probe_len);
            if (rc != 0)
                return rc;
            inf->deflate_probe = false;
            if (len > skip)
                return hc_inflate_run(h, inf, data + skip, len - skip);
            return 0;
        }
    }
    return hc_inflate_run(h, inf, data, len);
}

static int hc_inflater_finish(TJSHttpClient *h, HCInflater *inf) {
    if (!inf->enabled)
        return 0;
    if (!inf->started) {
        /* Empty body with a declared encoding: nothing to do. */
        return 0;
    }

    int rc = 0;
    for (;;) {
        uint8_t out[16384];
        inf->stream.next_in = NULL;
        inf->stream.avail_in = 0;
        inf->stream.next_out = out;
        inf->stream.avail_out = sizeof(out);
        int ret = mz_inflate(&inf->stream, MZ_FINISH);
        size_t produced = sizeof(out) - inf->stream.avail_out;
        if (produced > 0)
            tjs_net_queue_data(&h->events, TJS_NET_EV_DATA, out, produced);
        if (ret == MZ_STREAM_END)
            break;
        if (ret != MZ_OK && ret != MZ_BUF_ERROR) {
            rc = -1;
            break;
        }
        if (produced == 0)
            break;
    }
    hc_inflater_free(inf);
    return rc;
}

static int hc_reader_more(HCReader *r) {
    if (r->pos < r->len)
        return (int)(r->len - r->pos);
    if (r->eof)
        return 0;

    ssize_t n = tjs_net_read(&r->conn, r->buf, sizeof(r->buf),
                             r->err, sizeof(r->err));
    if (n > 0) {
        r->len = (size_t)n;
        r->pos = 0;
        return (int)n;
    }
    if (n == 0) {
        r->eof = true;
        return 0;
    }
    return (int)n;
}

static int hc_reader_getc(HCReader *r, uint8_t *c) {
    int n = hc_reader_more(r);
    if (n <= 0)
        return n;
    *c = r->buf[r->pos++];
    return 1;
}

/* Reads one CRLF/LF-terminated line; returns length or <0 on error/EOF. */
static int hc_reader_line(HCReader *r, char *out, size_t cap) {
    size_t used = 0;

    for (;;) {
        uint8_t c;
        int n = hc_reader_getc(r, &c);
        if (n <= 0)
            return n == 0 ? -4 : n; /* -4: EOF, distinct from abort (-2) */
        if (c == '\n')
            break;
        if (used + 1 < cap)
            out[used++] = (char)c;
    }
    if (used > 0 && out[used - 1] == '\r')
        used--;
    out[used] = '\0';
    return (int)used;
}

static bool hc_header_is(const char *line, const char *name) {
    size_t n = strlen(name);
    return strncasecmp(line, name, n) == 0 && line[n] == ':';
}

static const char *hc_header_value(const char *line) {
    const char *p = strchr(line, ':');
    if (p == NULL)
        return "";
    p++;
    while (*p == ' ' || *p == '\t')
        p++;
    return p;
}

static int hc_io_result(HCReader *r, int n, const char *what) {
    if (n == -2 || n == -3)
        return n;
    snprintf(r->err, sizeof(r->err), "%s", what);
    return -1;
}

static void cookie_store(const char *host, const char *request_path,
                         const char *set_cookie);

static void hc_complete_error(TJSHttpClient *h, int code, const char *reason) {
    const char *error = code == -2 ? "ABORTED"
                      : code == -3 ? "TIMED_OUT"
                      : "ERROR";
    tjs_net_queue_key(&h->events, TJS_NET_EV_COMPLETE, code, error, reason);
    uv_async_send(&h->async);
}

static int hc_build_request(TJSHttpClient *h, const uint8_t *body, size_t body_len);

/* Blocking (worker-thread) wait for a streaming upload to finish.  The body
 * is buffered in memory and then sent once with a Content-Length header.  Each
 * time new data arrives a DRAIN event asks fetch to pull another chunk. */
static int hc_wait_stream_body(TJSHttpClient *h, tjs_net_conn *conn,
                               char *err, size_t errlen) {
    /* Fetch pulls one chunk per DRAIN event; hc_send_data queues the next
     * event, so the first one primes the pump. */
    tjs_net_queue_push(&h->events, tjs_net_ev_new(TJS_NET_EV_DRAIN));
    uv_async_send(&h->async);

    for (;;) {
        if (atomic_load(&h->aborted)) {
            snprintf(err, errlen, "request aborted");
            return -2;
        }
        if (conn->deadline_ms != 0 && tjs_net_now_ms() >= conn->deadline_ms) {
            snprintf(err, errlen, "request timed out");
            return -3;
        }

        uv_mutex_lock(&h->body_lock);
        bool done = h->stream_done;
        size_t len = h->stream_len;
        if (!done)
            uv_cond_timedwait(&h->body_cond, &h->body_lock, 50 * 1000000ULL);
        uv_mutex_unlock(&h->body_lock);

        if (done) {
            if (hc_build_request(h, h->stream_body, len) != 0) {
                snprintf(err, errlen, "out of memory");
                return -1;
            }
            return 0;
        }
    }
}

static void hc_worker(TJSHttpClient *h) {
    HCReader *r = tjs__mallocz(sizeof(*r));
    HCInflater inf;
    int result = 0;

    memset(&inf, 0, sizeof(inf));

    if (r == NULL) {
        hc_complete_error(h, -1, "out of memory");
        return;
    }

    tjs_net_url *u = &h->parsed;
    result = tjs_net_connect(&r->conn, u->host, u->port, u->tls,
                             h->allow_insecure, h->ca_path, &h->aborted,
                             h->timeout_ms, r->err, sizeof(r->err));
    if (result != 0) {
        hc_complete_error(h, result, r->err);
        tjs_net_close(&r->conn);
        tjs__free(r);
        return;
    }

    /* The JS layer stores this as response.url (before following redirects). */
    tjs_net_queue_key(&h->events, TJS_NET_EV_URL, 0, h->url, NULL);
    uv_async_send(&h->async);

    if (h->streaming) {
        int sr = hc_wait_stream_body(h, &r->conn, r->err, sizeof(r->err));
        if (sr != 0) {
            result = sr;
            goto done;
        }
    }

    int wr = (int)tjs_net_write(&r->conn, h->req, h->req_len,
                                r->err, sizeof(r->err));
    if (wr < 0) {
        result = wr;
        goto done;
    }

    for (;;) {
        char line[HC_MAX_HEADER_LINE];
        int n = hc_reader_line(r, line, sizeof(line));
        if (n < 0) {
            result = hc_io_result(r, n, "connection closed before status line");
            goto done;
        }
        if (n == 0)
            continue;

        int status = 0;
        if (strncmp(line, "HTTP/", 5) != 0) {
            snprintf(r->err, sizeof(r->err), "malformed status line");
            result = -1;
            goto done;
        }
        {
            const char *sp = strchr(line, ' ');
            char *endp = NULL;
            if (sp == NULL || sp[1] < '0' || sp[1] > '9') {
                snprintf(r->err, sizeof(r->err), "malformed status line");
                result = -1;
                goto done;
            }
            status = (int)strtol(sp + 1, &endp, 10);
            if (endp == sp + 1 || status < 100 || status > 999) {
                snprintf(r->err, sizeof(r->err), "malformed status line");
                result = -1;
                goto done;
            }
        }

        size_t content_length = 0;
        bool have_content_length = false;
        bool chunked = false;
        int header_count = 0;
        bool interim = status >= 100 && status < 200;
        char content_encoding[64] = "";

        /* Status is delivered before its headers: fetch's redirect handler
         * swaps onheader inside onstatus to capture Location. */
        if (!interim) {
            tjs_net_queue_status(&h->events, TJS_NET_EV_STATUS, status);
            uv_async_send(&h->async);
        }

        for (;;) {
            n = hc_reader_line(r, line, sizeof(line));
            if (n < 0) {
                result = hc_io_result(r, n, "connection closed in headers");
                goto done;
            }
            if (n == 0)
                break;
            if (++header_count > HC_MAX_HEADERS)
                continue;

            if (hc_header_is(line, "Content-Length")) {
                content_length = (size_t)strtoull(hc_header_value(line), NULL, 10);
                have_content_length = true;
            } else if (hc_header_is(line, "Transfer-Encoding")) {
                if (strstr(hc_header_value(line), "chunked") != NULL)
                    chunked = true;
            } else if (hc_header_is(line, "Content-Encoding")) {
                snprintf(content_encoding, sizeof(content_encoding), "%s",
                         hc_header_value(line));
            } else if (h->enable_cookies && !interim &&
                       hc_header_is(line, "Set-Cookie")) {
                cookie_store(u->host, u->path, hc_header_value(line));
            }

            if (!interim) {
                const char *colon = strchr(line, ':');
                if (colon != NULL) {
                    char name[256];
                    size_t nlen = (size_t)(colon - line);
                    if (nlen >= sizeof(name))
                        nlen = sizeof(name) - 1;
                    memcpy(name, line, nlen);
                    name[nlen] = '\0';
                    tjs_net_queue_key(&h->events, TJS_NET_EV_HEADER, 0,
                                      name, hc_header_value(line));
                }
            }
        }

        if (interim)
            continue;

        tjs_net_queue_push(&h->events, tjs_net_ev_new(TJS_NET_EV_HEADERS_END));
        uv_async_send(&h->async);

        bool no_body = status == 204 || status == 304 ||
                       strcasecmp(h->method, "HEAD") == 0;

        hc_inflater_init(&inf, content_encoding);

        if (!no_body) {
            if (chunked) {
                for (;;) {
                    n = hc_reader_line(r, line, sizeof(line));
                    if (n < 0) {
                        result = hc_io_result(r, n, "connection closed in chunked body");
                        goto done;
                    }
                    char *endp = NULL;
                    unsigned long long chunk = strtoull(line, &endp, 16);
                    if (endp == line || chunk == 0)
                        break;

                    /* hc_emit_exact needs the owning client for the queue. */
                    while (chunk > 0) {
                        int m = hc_reader_more(r);
                        if (m <= 0) {
                            result = hc_io_result(r, m, "connection closed in chunk");
                            goto done;
                        }
                        size_t avail = r->len - r->pos;
                        size_t take = avail < chunk ? avail : (size_t)chunk;
                        if (hc_emit_body(h, &inf, r->buf + r->pos, take) != 0) {
                            snprintf(r->err, sizeof(r->err),
                                     "invalid compressed response");
                            result = -1;
                            goto done;
                        }
                        r->pos += take;
                        chunk -= take;
                    }
                    uint8_t cr, lf;
                    if (hc_reader_getc(r, &cr) <= 0 ||
                        hc_reader_getc(r, &lf) <= 0) {
                        result = -1;
                        snprintf(r->err, sizeof(r->err), "connection closed after chunk");
                        goto done;
                    }
                }
                /* trailers */
                for (;;) {
                    n = hc_reader_line(r, line, sizeof(line));
                    if (n <= 0)
                        break;
                }
            } else if (have_content_length) {
                size_t remain = content_length;
                while (remain > 0) {
                    int m = hc_reader_more(r);
                    if (m <= 0) {
                        result = hc_io_result(r, m, "connection closed before body end");
                        goto done;
                    }
                    size_t avail = r->len - r->pos;
                    size_t take = avail < remain ? avail : remain;
                    if (hc_emit_body(h, &inf, r->buf + r->pos, take) != 0) {
                        snprintf(r->err, sizeof(r->err),
                                 "invalid compressed response");
                        result = -1;
                        goto done;
                    }
                    r->pos += take;
                    remain -= take;
                    uv_async_send(&h->async);
                }
            } else {
                for (;;) {
                    if (r->pos < r->len) {
                        if (hc_emit_body(h, &inf, r->buf + r->pos,
                                         r->len - r->pos) != 0) {
                            snprintf(r->err, sizeof(r->err),
                                     "invalid compressed response");
                            result = -1;
                            goto done;
                        }
                        r->pos = r->len;
                        uv_async_send(&h->async);
                    }
                    int m = hc_reader_more(r);
                    if (m == 0)
                        break;
                    if (m < 0) {
                        result = m;
                        goto done;
                    }
                }
            }
        }

        if (!no_body && hc_inflater_finish(h, &inf) != 0) {
            snprintf(r->err, sizeof(r->err), "invalid compressed response");
            result = -1;
            goto done;
        }

        uv_async_send(&h->async);
        tjs_net_close(&r->conn);
        tjs__free(r);
        tjs_net_queue_complete(&h->events, NULL, NULL);
        uv_async_send(&h->async);
        return;
    }

done: {
    char reason[192];
    hc_inflater_free(&inf);
    hc_inflater_free(&inf);
    snprintf(reason, sizeof(reason), "%s", r->err);
    tjs_net_close(&r->conn);
    tjs__free(r);
    hc_complete_error(h, result, reason);
    return;
}
}

/* ------------------------------------------------------------------ */
/* Loop-thread delivery                                                */
/* ------------------------------------------------------------------ */

static void hc_call(TJSHttpClient *h, int cb, int argc, JSValue *argv) {
    if (!JS_IsFunction(h->ctx, h->callbacks[cb]))
        return;
    tjs_call_handler(h->ctx, h->callbacks[cb], argc, argv);
}

static void hc_async_cb(uv_async_t *handle) {
    TJSHttpClient *h = handle->data;
    tjs_net_ev *ev = tjs_net_queue_take_all(&h->events);

    while (ev != NULL) {
        tjs_net_ev *next = ev->next;
        if (!h->detached) {
            switch (ev->type) {
            case TJS_NET_EV_URL: {
                JSValue arg = JS_NewString(h->ctx, ev->a ? ev->a : "");
                hc_call(h, HC_CALLBACK_URL, 1, &arg);
                JS_FreeValue(h->ctx, arg);
                break;
            }
            case TJS_NET_EV_STATUS: {
                JSValue arg = JS_NewInt32(h->ctx, ev->status);
                hc_call(h, HC_CALLBACK_STATUS, 1, &arg);
                JS_FreeValue(h->ctx, arg);
                break;
            }
            case TJS_NET_EV_HEADER: {
                JSValue args[2] = {
                    JS_NewString(h->ctx, ev->a ? ev->a : ""),
                    JS_NewString(h->ctx, ev->b ? ev->b : ""),
                };
                hc_call(h, HC_CALLBACK_HEADER, 2, args);
                JS_FreeValue(h->ctx, args[0]);
                JS_FreeValue(h->ctx, args[1]);
                break;
            }
            case TJS_NET_EV_HEADERS_END:
                hc_call(h, HC_CALLBACK_HEADERSCOMPLETE, 0, NULL);
                break;
            case TJS_NET_EV_DRAIN:
                hc_call(h, HC_CALLBACK_DRAIN, 0, NULL);
                break;
            case TJS_NET_EV_DATA: {
                JSValue arg = JS_NewArrayBufferCopy(h->ctx, ev->data, ev->len);
                hc_call(h, HC_CALLBACK_DATA, 1, &arg);
                JS_FreeValue(h->ctx, arg);
                break;
            }
            case TJS_NET_EV_COMPLETE: {
                if (!h->completed) {
                    JSValue args[2];
                    int argc;
                    if (ev->a != NULL) {
                        args[0] = JS_NewString(h->ctx, ev->a);
                        args[1] = JS_NewString(h->ctx, ev->b ? ev->b : "");
                        argc = 2;
                    } else {
                        args[0] = JS_UNDEFINED;
                        args[1] = JS_UNDEFINED;
                        argc = 2;
                    }
                    hc_call(h, HC_CALLBACK_COMPLETE, argc, args);
                    if (argc == 2) {
                        JS_FreeValue(h->ctx, args[0]);
                        JS_FreeValue(h->ctx, args[1]);
                    }

                    h->completed = true;
                    if (h->thread_started && !h->joined) {
                        uv_thread_join(&h->thread);
                        h->joined = true;
                    }
                    tjs__handle_unpin(h->ctx, &h->pin);
                    hc_maybe_close(h);
                }
                break;
            }
            default:
                break;
            }
        }
        tjs_net_ev_free(ev);
        ev = next;
        if (h->completed)
            break;
    }

    while (ev != NULL) {
        tjs_net_ev *next = ev->next;
        tjs_net_ev_free(ev);
        ev = next;
    }
}

/* ------------------------------------------------------------------ */
/* In-memory cookie jar (process-wide, opt-in via setEnableCookies)     */
/* ------------------------------------------------------------------ */

typedef struct CookieEntry {
    struct CookieEntry *next;
    char *domain;
    char *path;
    char *name;
    char *value;
    bool secure;
} CookieEntry;

#define COOKIE_MAX_ENTRIES 256

static uv_once_t cookie_once = UV_ONCE_INIT;
static uv_mutex_t cookie_lock;
static CookieEntry *cookie_list;
static size_t cookie_count;

static void cookie_init(void) {
    uv_mutex_init(&cookie_lock);
}

static void cookie_ensure_init(void) {
    uv_once(&cookie_once, cookie_init);
}

static void cookie_trim(char **s) {
    while (**s == ' ' || **s == '\t')
        (*s)++;
    char *end = *s + strlen(*s);
    while (end > *s && (end[-1] == ' ' || end[-1] == '\t'))
        *--end = '\0';
}

static bool cookie_has_control_chars(const char *s) {
    for (; *s != '\0'; s++) {
        unsigned char c = (unsigned char)*s;
        if (c < 0x20 || c == 0x7f)
            return true;
    }
    return false;
}

static bool cookie_pair_is_safe(const char *name, const char *value) {
    return !cookie_has_control_chars(name) && !cookie_has_control_chars(value) &&
           strchr(name, ';') == NULL && strchr(value, ';') == NULL;
}

static bool cookie_domain_match(const char *host, const char *domain) {
    if (strcasecmp(host, domain) == 0)
        return true;
    size_t hlen = strlen(host);
    size_t dlen = strlen(domain);
    return hlen > dlen && host[hlen - dlen - 1] == '.' &&
           strcasecmp(host + hlen - dlen, domain) == 0;
}

static bool cookie_path_match(const char *request_path, const char *cookie_path) {
    size_t rlen = strlen(request_path);
    size_t clen = strlen(cookie_path);
    if (clen == 0)
        return true;
    if (strncmp(request_path, cookie_path, clen) != 0)
        return false;
    if (rlen == clen)
        return true;
    return cookie_path[clen - 1] == '/' || request_path[clen] == '/';
}

static void cookie_remove_locked(CookieEntry **link) {
    CookieEntry *entry = *link;
    *link = entry->next;
    if (cookie_count > 0)
        cookie_count--;
    tjs__free(entry->domain);
    tjs__free(entry->path);
    tjs__free(entry->name);
    tjs__free(entry->value);
    tjs__free(entry);
}

/* Parse one Set-Cookie header from the response of `host`/`request_path`. */
static void cookie_store(const char *host, const char *request_path,
                         const char *set_cookie) {
    char *copy = tjs__strdup(set_cookie);
    if (copy == NULL)
        return;

    char *domain = tjs__strdup(host);
    char *path = NULL;
    char *name = NULL;
    char *value = NULL;
    bool secure = false;
    bool expired = false;

    char *first = copy;
    char *semi = strchr(first, ';');
    if (semi != NULL)
        *semi = '\0';
    char *eq = strchr(first, '=');
    if (eq != NULL) {
        *eq = '\0';
        name = tjs__strdup(first);
        value = tjs__strdup(eq + 1);
        if (name != NULL)
            cookie_trim(&name);
        if (value != NULL)
            cookie_trim(&value);
    }

    for (char *p = semi != NULL ? semi + 1 : NULL; p != NULL && *p != '\0';) {
        char *next = strchr(p, ';');
        if (next != NULL)
            *next = '\0';
        char *attr = p;
        cookie_trim(&attr);
        if (strncasecmp(attr, "Domain=", 7) == 0) {
            char *v = attr + 7;
            cookie_trim(&v);
            while (*v == '.')
                v++;
            tjs__free(domain);
            domain = tjs__strdup(v);
        } else if (strncasecmp(attr, "Path=", 5) == 0) {
            char *v = attr + 5;
            cookie_trim(&v);
            tjs__free(path);
            path = tjs__strdup(v);
        } else if (strcasecmp(attr, "Secure") == 0) {
            secure = true;
        } else if (strncasecmp(attr, "Max-Age=", 8) == 0) {
            if (atol(attr + 8) <= 0)
                expired = true;
        }
        p = next != NULL ? next + 1 : NULL;
    }

    if (name == NULL || value == NULL || domain == NULL || name[0] == '\0' ||
        !cookie_pair_is_safe(name, value) ||
        cookie_has_control_chars(domain) ||
        (path != NULL && cookie_has_control_chars(path))) {
        tjs__free(copy);
        tjs__free(domain);
        tjs__free(path);
        tjs__free(name);
        tjs__free(value);
        return;
    }

    if (path == NULL || path[0] == '\0') {
        /* RFC 6265 default-path: the request path up to its last '/'. */
        char *slash = strrchr(request_path, '/');
        size_t plen = slash != NULL ? (size_t)(slash - request_path) : 0;
        if (plen == 0)
            plen = 1;
        path = tjs__malloc(plen + 1);
        if (path == NULL) {
            tjs__free(copy);
            tjs__free(domain);
            tjs__free(name);
            tjs__free(value);
            return;
        }
        memcpy(path, request_path, plen);
        path[plen] = '\0';
    }

    if (!cookie_domain_match(host, domain)) {
        tjs__free(copy);
        tjs__free(domain);
        tjs__free(path);
        tjs__free(name);
        tjs__free(value);
        return;
    }

    cookie_ensure_init();
    uv_mutex_lock(&cookie_lock);
    CookieEntry **link = &cookie_list;
    while (*link != NULL) {
        CookieEntry *e = *link;
        if (strcasecmp(e->domain, domain) == 0 &&
            strcmp(e->path, path) == 0 && strcmp(e->name, name) == 0) {
            cookie_remove_locked(link);
            break;
        }
        link = &e->next;
    }
    if (!expired) {
        /* Bound the jar: evict the oldest entry (the tail) when full. */
        while (cookie_count >= COOKIE_MAX_ENTRIES) {
            CookieEntry **last = &cookie_list;
            while ((*last)->next != NULL)
                last = &(*last)->next;
            cookie_remove_locked(last);
        }
        CookieEntry *e = tjs__mallocz(sizeof(*e));
        if (e != NULL) {
            e->domain = domain;
            e->path = path;
            e->name = name;
            e->value = value;
            e->secure = secure;
            e->next = cookie_list;
            cookie_list = e;
            cookie_count++;
            domain = path = name = value = NULL;
        }
    }
    uv_mutex_unlock(&cookie_lock);

    tjs__free(copy);
    tjs__free(domain);
    tjs__free(path);
    tjs__free(name);
    tjs__free(value);
}

/* Append a Cookie header when the jar has matching entries. */
static void cookie_append_header(tjs_net_buf *req, const char *host,
                                 const char *path, bool secure) {
    cookie_ensure_init();
    uv_mutex_lock(&cookie_lock);

    tjs_net_buf cookies;
    tjs_net_buf_init(&cookies);
    for (CookieEntry *e = cookie_list; e != NULL; e = e->next) {
        if ((e->secure && !secure) || !cookie_domain_match(host, e->domain) ||
            !cookie_path_match(path, e->path))
            continue;
        if (cookies.len > 0)
            tjs_net_buf_append_str(&cookies, "; ");
        tjs_net_buf_append_str(&cookies, e->name);
        tjs_net_buf_append_str(&cookies, "=");
        tjs_net_buf_append_str(&cookies, e->value);
    }
    uv_mutex_unlock(&cookie_lock);

    if (cookies.len > 0) {
        tjs_net_buf_append_str(req, "Cookie: ");
        tjs_net_buf_append(req, cookies.data, cookies.len);
        tjs_net_buf_append_str(req, "\r\n");
    }
    tjs_net_buf_free(&cookies);
}

/* ------------------------------------------------------------------ */
/* JS API                                                              */
/* ------------------------------------------------------------------ */

static JSValue tjs_httpclient_constructor(JSContext *ctx, JSValue new_target,
                                          int argc, JSValue *argv) {
    (void)new_target;
    (void)argc;
    (void)argv;

    JSValue obj = JS_NewObjectClass(ctx, tjs__class_id(ctx, TJS_CLASS_HTTPCLIENT));
    if (JS_IsException(obj))
        return obj;

    TJSHttpClient *h = tjs__mallocz(sizeof(*h));
    if (h == NULL) {
        JS_FreeValue(ctx, obj);
        return JS_ThrowOutOfMemory(ctx);
    }

    h->ctx = ctx;
    h->pin.obj = JS_UNDEFINED;
    h->pin.detach = hc_detach;
    for (int i = 0; i < HC_CALLBACK_MAX; i++)
        h->callbacks[i] = JS_UNDEFINED;
    tjs_net_queue_init(&h->events);
    uv_mutex_init(&h->body_lock);
    uv_cond_init(&h->body_cond);
    atomic_init(&h->aborted, false);
    uv_async_init(tjs_get_loop(ctx), &h->async, hc_async_cb);
    h->async.data = h;

    JS_SetOpaque(obj, h);
    return obj;
}

static JSValue hc_callback_get(JSContext *ctx, JSValue this_val, int magic) {
    TJSHttpClient *h = tjs_httpclient_get(ctx, this_val);
    if (h == NULL)
        return JS_EXCEPTION;
    return JS_DupValue(ctx, h->callbacks[magic]);
}

static JSValue hc_callback_set(JSContext *ctx, JSValue this_val, JSValue value,
                               int magic) {
    TJSHttpClient *h = tjs_httpclient_get(ctx, this_val);
    if (h == NULL)
        return JS_EXCEPTION;
    if (JS_IsFunction(ctx, value) || JS_IsUndefined(value) || JS_IsNull(value)) {
        JS_FreeValue(ctx, h->callbacks[magic]);
        h->callbacks[magic] = JS_DupValue(ctx, value);
    }
    return JS_UNDEFINED;
}

static JSValue hc_timeout_get(JSContext *ctx, JSValue this_val) {
    TJSHttpClient *h = tjs_httpclient_get(ctx, this_val);
    if (h == NULL)
        return JS_EXCEPTION;
    return JS_NewInt32(ctx, h->timeout_ms);
}

static JSValue hc_timeout_set(JSContext *ctx, JSValue this_val, JSValue value) {
    TJSHttpClient *h = tjs_httpclient_get(ctx, this_val);
    if (h == NULL)
        return JS_EXCEPTION;
    int32_t timeout;
    if (JS_ToInt32(ctx, &timeout, value))
        return JS_EXCEPTION;
    if (timeout < 0)
        timeout = 0;
    h->timeout_ms = timeout;
    return JS_UNDEFINED;
}

static JSValue hc_streaming_get(JSContext *ctx, JSValue this_val) {
    TJSHttpClient *h = tjs_httpclient_get(ctx, this_val);
    if (h == NULL)
        return JS_EXCEPTION;
    return JS_NewBool(ctx, h->streaming);
}

static JSValue hc_streaming_set(JSContext *ctx, JSValue this_val, JSValue value) {
    TJSHttpClient *h = tjs_httpclient_get(ctx, this_val);
    if (h == NULL)
        return JS_EXCEPTION;
    if (h->sent)
        return JS_ThrowTypeError(ctx, "Cannot change streaming mode after request started");
    h->streaming = JS_ToBool(ctx, value);
    return JS_UNDEFINED;
}

static JSValue hc_set_allow_insecure(JSContext *ctx, JSValue this_val,
                                     int argc, JSValue *argv) {
    (void)argc;
    TJSHttpClient *h = tjs_httpclient_get(ctx, this_val);
    if (h == NULL)
        return JS_EXCEPTION;
    h->allow_insecure = JS_ToBool(ctx, argv[0]);
    return JS_UNDEFINED;
}

static JSValue hc_set_enable_cookies(JSContext *ctx, JSValue this_val,
                                     int argc, JSValue *argv) {
    (void)argc;
    TJSHttpClient *h = tjs_httpclient_get(ctx, this_val);
    if (h == NULL)
        return JS_EXCEPTION;
    /* Accepted for API compatibility; there is no persistent cookie jar yet. */
    h->enable_cookies = JS_ToBool(ctx, argv[0]);
    return JS_UNDEFINED;
}

static int hc_add_header(TJSHttpClient *h, const char *name, const char *value) {
    if (h->nheaders >= HC_MAX_HEADERS)
        return -1;
    char *n = tjs__strdup(name);
    char *v = tjs__strdup(value);
    if (n == NULL || v == NULL) {
        tjs__free(n);
        tjs__free(v);
        return -1;
    }
    h->headers[h->nheaders].name = n;
    h->headers[h->nheaders].value = v;
    h->nheaders++;
    return 0;
}

static JSValue hc_set_request_header(JSContext *ctx, JSValue this_val,
                                     int argc, JSValue *argv) {
    (void)argc;
    TJSHttpClient *h = tjs_httpclient_get(ctx, this_val);
    if (h == NULL)
        return JS_EXCEPTION;
    if (h->sent)
        return JS_ThrowTypeError(ctx, "Request already sent");

    const char *name = JS_ToCString(ctx, argv[0]);
    const char *value = JS_ToCString(ctx, argv[1]);
    if (name == NULL || value == NULL) {
        JS_FreeCString(ctx, name);
        JS_FreeCString(ctx, value);
        return JS_EXCEPTION;
    }

    int r = hc_add_header(h, name, value);
    JS_FreeCString(ctx, name);
    JS_FreeCString(ctx, value);
    if (r != 0)
        return JS_ThrowOutOfMemory(ctx);
    return JS_UNDEFINED;
}

static bool hc_is_hop_by_hop(const char *name) {
    return strcasecmp(name, "Connection") == 0 ||
           strcasecmp(name, "Keep-Alive") == 0 ||
           strcasecmp(name, "Proxy-Connection") == 0 ||
           strcasecmp(name, "Transfer-Encoding") == 0 ||
           strcasecmp(name, "Upgrade") == 0 ||
           strcasecmp(name, "Host") == 0 ||
           strcasecmp(name, "Content-Length") == 0;
}

static bool hc_has_header(const TJSHttpClient *h, const char *name) {
    for (size_t i = 0; i < h->nheaders; i++) {
        if (strcasecmp(h->headers[i].name, name) == 0)
            return true;
    }
    return false;
}

static int hc_build_request(TJSHttpClient *h, const uint8_t *body, size_t body_len) {
    tjs_net_buf req;
    tjs_net_buf_init(&req);

    char host_hdr[300];
    if ((h->parsed.tls && h->parsed.port == 443) ||
        (!h->parsed.tls && h->parsed.port == 80))
        snprintf(host_hdr, sizeof(host_hdr), "%s", h->parsed.host);
    else
        snprintf(host_hdr, sizeof(host_hdr), "%s:%d", h->parsed.host, h->parsed.port);

    if (tjs_net_buf_printf(&req, "%s %s HTTP/1.1\r\n", h->method, h->parsed.path) != 0 ||
        tjs_net_buf_printf(&req, "Host: %s\r\n", host_hdr) != 0 ||
        tjs_net_buf_append_str(&req, "User-Agent: txiki.js/ewokos\r\n") != 0 ||
        tjs_net_buf_append_str(&req, "Accept: */*\r\n") != 0 ||
        tjs_net_buf_append_str(&req, "Connection: close\r\n") != 0) {
        tjs_net_buf_free(&req);
        return -1;
    }

    if (!hc_has_header(h, "Accept-Encoding")) {
        if (tjs_net_buf_append_str(&req, "Accept-Encoding: gzip, deflate\r\n") != 0) {
            tjs_net_buf_free(&req);
            return -1;
        }
    }

    if (h->enable_cookies)
        cookie_append_header(&req, h->parsed.host, h->parsed.path,
                             h->parsed.tls);

    for (size_t i = 0; i < h->nheaders; i++) {
        if (hc_is_hop_by_hop(h->headers[i].name))
            continue;
        if (tjs_net_buf_printf(&req, "%s: %s\r\n", h->headers[i].name,
                               h->headers[i].value) != 0) {
            tjs_net_buf_free(&req);
            return -1;
        }
    }

    if (body_len > 0 || strcasecmp(h->method, "POST") == 0 ||
        strcasecmp(h->method, "PUT") == 0 ||
        strcasecmp(h->method, "PATCH") == 0) {
        if (tjs_net_buf_printf(&req, "Content-Length: %zu\r\n", body_len) != 0) {
            tjs_net_buf_free(&req);
            return -1;
        }
    }

    if (tjs_net_buf_append_str(&req, "\r\n") != 0 ||
        (body_len > 0 && tjs_net_buf_append(&req, body, body_len) != 0)) {
        tjs_net_buf_free(&req);
        return -1;
    }

    h->req = req.data;
    h->req_len = req.len;
    return 0;
}

static JSValue hc_open(JSContext *ctx, JSValue this_val, int argc, JSValue *argv) {
    TJSHttpClient *h = tjs_httpclient_get(ctx, this_val);
    if (h == NULL)
        return JS_EXCEPTION;
    if (h->sent)
        return JS_ThrowTypeError(ctx, "Request already sent");

    const char *method = JS_ToCString(ctx, argv[0]);
    const char *url = JS_ToCString(ctx, argv[1]);
    if (method == NULL || url == NULL) {
        JS_FreeCString(ctx, method);
        JS_FreeCString(ctx, url);
        return JS_EXCEPTION;
    }

    h->method = tjs__strdup(method);
    h->url = tjs__strdup(url);
    JS_FreeCString(ctx, method);
    JS_FreeCString(ctx, url);
    if (h->method == NULL || h->url == NULL)
        return JS_ThrowOutOfMemory(ctx);

    if (tjs_net_url_parse(h->url, &h->parsed) != 0)
        return JS_ThrowTypeError(ctx, "invalid URL");

    const char *ca = TJS_GetRuntime(ctx)->lws.ca_bundle_path;
    if (ca != NULL) {
        h->ca_path = tjs__strdup(ca);
        if (h->ca_path == NULL)
            return JS_ThrowOutOfMemory(ctx);
    }

    if (!h->streaming) {
        const uint8_t *body = NULL;
        size_t body_len = 0;
        size_t body_size = 0;
        if (argc >= 3 && !JS_IsNull(argv[2]) && !JS_IsUndefined(argv[2])) {
            if (JS_IsString(argv[2])) {
                const char *s = JS_ToCStringLen(ctx, &body_size, argv[2]);
                if (s == NULL)
                    return JS_EXCEPTION;
                body = (const uint8_t *)s;
                body_len = body_size;
                if (hc_build_request(h, body, body_len) != 0) {
                    JS_FreeCString(ctx, s);
                    return JS_ThrowOutOfMemory(ctx);
                }
                JS_FreeCString(ctx, s);
            } else if (JS_GetTypedArrayType(argv[2]) == JS_TYPED_ARRAY_UINT8) {
                body = JS_GetUint8Array(ctx, &body_size, argv[2]);
                if (body == NULL)
                    return JS_EXCEPTION;
                body_len = body_size;
                if (hc_build_request(h, body, body_len) != 0)
                    return JS_ThrowOutOfMemory(ctx);
            } else {
                return JS_ThrowTypeError(ctx, "Expected string, Uint8Array, or null");
            }
        } else {
            if (hc_build_request(h, NULL, 0) != 0)
                return JS_ThrowOutOfMemory(ctx);
        }
    }

    tjs__handle_pin(ctx, &h->pin, this_val);
    h->sent = true;

    tjs_net_global_init();
    if (uv_thread_create(&h->thread, (uv_thread_cb)hc_worker, h) != 0) {
        h->sent = false;
        tjs__handle_unpin(ctx, &h->pin);
        return JS_ThrowPlainError(ctx, "Connection failed");
    }
    h->thread_started = true;
    return JS_UNDEFINED;
}

static JSValue hc_send_data(JSContext *ctx, JSValue this_val, int argc, JSValue *argv) {
    (void)argc;
    TJSHttpClient *h = tjs_httpclient_get(ctx, this_val);
    if (h == NULL)
        return JS_EXCEPTION;
    if (!h->streaming)
        return JS_ThrowTypeError(ctx, "request body is not streaming");
    if (h->completed)
        return JS_UNDEFINED;

    if (JS_IsNull(argv[0]) || JS_IsUndefined(argv[0])) {
        uv_mutex_lock(&h->body_lock);
        h->stream_done = true;
        uv_cond_signal(&h->body_cond);
        uv_mutex_unlock(&h->body_lock);
        return JS_UNDEFINED;
    }

    size_t len = 0;
    const uint8_t *data;
    const char *str = NULL;
    if (JS_IsString(argv[0])) {
        str = JS_ToCStringLen(ctx, &len, argv[0]);
        if (str == NULL)
            return JS_EXCEPTION;
        data = (const uint8_t *)str;
    } else {
        data = JS_GetUint8Array(ctx, &len, argv[0]);
        if (data == NULL)
            return JS_EXCEPTION;
    }

    uv_mutex_lock(&h->body_lock);
    if (h->stream_len + len > h->stream_cap) {
        size_t cap = h->stream_cap ? h->stream_cap : 4096;
        while (cap < h->stream_len + len)
            cap *= 2;
        uint8_t *p = tjs__realloc(h->stream_body, cap);
        if (p == NULL) {
            uv_mutex_unlock(&h->body_lock);
            JS_FreeCString(ctx, str);
            return JS_ThrowOutOfMemory(ctx);
        }
        h->stream_body = p;
        h->stream_cap = cap;
    }
    memcpy(h->stream_body + h->stream_len, data, len);
    h->stream_len += len;
    uv_cond_signal(&h->body_cond);
    uv_mutex_unlock(&h->body_lock);

    /* The consumer drained one chunk; ask fetch for the next one. */
    if (!atomic_load(&h->aborted)) {
        tjs_net_queue_push(&h->events, tjs_net_ev_new(TJS_NET_EV_DRAIN));
        uv_async_send(&h->async);
    }

    JS_FreeCString(ctx, str);
    return JS_UNDEFINED;
}

static JSValue hc_abort(JSContext *ctx, JSValue this_val, int argc, JSValue *argv) {
    (void)argc;
    (void)argv;
    TJSHttpClient *h = tjs_httpclient_get(ctx, this_val);
    if (h == NULL)
        return JS_EXCEPTION;
    if (!h->completed)
        atomic_store(&h->aborted, true);
    return JS_UNDEFINED;
}

static const JSCFunctionListEntry tjs_httpclient_proto_funcs[] = {
    JS_CGETSET_MAGIC_DEF("onstatus", hc_callback_get, hc_callback_set, HC_CALLBACK_STATUS),
    JS_CGETSET_MAGIC_DEF("onurl", hc_callback_get, hc_callback_set, HC_CALLBACK_URL),
    JS_CGETSET_MAGIC_DEF("onheader", hc_callback_get, hc_callback_set, HC_CALLBACK_HEADER),
    JS_CGETSET_MAGIC_DEF("onheadersend", hc_callback_get, hc_callback_set, HC_CALLBACK_HEADERSCOMPLETE),
    JS_CGETSET_MAGIC_DEF("ondata", hc_callback_get, hc_callback_set, HC_CALLBACK_DATA),
    JS_CGETSET_MAGIC_DEF("oncomplete", hc_callback_get, hc_callback_set, HC_CALLBACK_COMPLETE),
    JS_CGETSET_MAGIC_DEF("ondrain", hc_callback_get, hc_callback_set, HC_CALLBACK_DRAIN),
    JS_CGETSET_DEF("timeout", hc_timeout_get, hc_timeout_set),
    JS_CGETSET_DEF("streaming", hc_streaming_get, hc_streaming_set),
    TJS_CFUNC_DEF("open", 3, hc_open),
    TJS_CFUNC_DEF("setRequestHeader", 2, hc_set_request_header),
    TJS_CFUNC_DEF("setEnableCookies", 1, hc_set_enable_cookies),
    TJS_CFUNC_DEF("setAllowInsecure", 1, hc_set_allow_insecure),
    TJS_CFUNC_DEF("sendData", 1, hc_send_data),
    TJS_CFUNC_DEF("abort", 0, hc_abort),
};

void tjs__mod_httpclient_init(JSContext *ctx, JSValue ns) {
    JSValue proto, obj;

    cookie_ensure_init();
    CHECK_EQ(tjs__class_register(ctx, TJS_CLASS_HTTPCLIENT, &tjs_httpclient_class), 0);
    proto = JS_NewObject(ctx);
    JS_SetPropertyFunctionList(ctx, proto, tjs_httpclient_proto_funcs,
                               countof(tjs_httpclient_proto_funcs));
    JS_SetClassProto(ctx, tjs__class_id(ctx, TJS_CLASS_HTTPCLIENT), proto);

    obj = JS_NewCFunction2(ctx, tjs_httpclient_constructor, "HttpClient", 0,
                           JS_CFUNC_constructor, 0);
    JS_DefinePropertyValueStr(ctx, ns, "HttpClient", obj, JS_PROP_C_W_E);
}
