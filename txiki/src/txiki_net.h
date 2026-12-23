/*
 * Minimal socket + wolfSSL transport used by the EwokOS txiki network
 * modules (HttpClient, WebSocket).
 *
 * The upstream txiki.js high stack is built on libwebsockets + mbedTLS.
 * EwokOS ships wolfSSL and a plain POSIX socket stack instead, so these
 * modules implement only the subset the JS fetch/WebSocket polyfills need:
 * HTTP/1.1 and RFC 6455 over TCP, optionally wrapped in TLS.
 *
 * The transport calls are blocking from the caller's point of view but use
 * non-blocking sockets and poll() with short slices, so a worker thread can
 * notice abort/timeout without any cross-thread fd operations.
 */

#ifndef TJS_NET_H
#define TJS_NET_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <uv.h>
#include <wolfssl/ssl.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
} tjs_net_buf;

typedef struct {
    char *scheme;
    char *host;
    char *path; /* origin-form: path plus optional query */
    int port;
    bool tls;
} tjs_net_url;

int tjs_net_url_parse(const char *url, tjs_net_url *out);
void tjs_net_url_free(tjs_net_url *url);

void tjs_net_buf_init(tjs_net_buf *buf);
void tjs_net_buf_free(tjs_net_buf *buf);
int tjs_net_buf_append(tjs_net_buf *buf, const void *data, size_t len);
int tjs_net_buf_append_str(tjs_net_buf *buf, const char *str);
int tjs_net_buf_printf(tjs_net_buf *buf, const char *fmt, ...);

uint64_t tjs_net_now_ms(void);
uint32_t tjs_net_random_u32(void);

void tjs_net_global_init(void);

/* One TCP (optionally TLS) connection. fd/ssl are owned by the worker
 * thread; abort is the only field mutated from another thread. */
typedef struct {
    int fd;
    bool tls;
    bool insecure;
    char *host;
    int port;
    int timeout_ms; /* total budget for connect/handshake; 0 = no limit */
    uint64_t deadline_ms;
    WOLFSSL_CTX *ctx;
    WOLFSSL *ssl;
    bool ctx_shared; /* process-wide cached context, not freed per connection */
    atomic_bool *aborted;
} tjs_net_conn;

/* host is the plain DNS name (SNI / certificate check); ca_path overrides the
 * embedded Mozilla bundle when non-NULL.  Returns 0 on success. */
int tjs_net_connect(tjs_net_conn *conn, const char *host, int port, bool tls,
                    bool insecure, const char *ca_path, atomic_bool *aborted,
                    int timeout_ms, char *err, size_t errlen);

ssize_t tjs_net_read(tjs_net_conn *conn, void *buf, size_t len,
                     char *err, size_t errlen);
ssize_t tjs_net_write(tjs_net_conn *conn, const void *buf, size_t len,
                      char *err, size_t errlen);
void tjs_net_close(tjs_net_conn *conn);

/* Event queue drained on the loop thread.  Events are produced by a worker
 * thread and own all their strings/buffers. */
typedef enum {
    TJS_NET_EV_URL = 0,
    TJS_NET_EV_STATUS,
    TJS_NET_EV_HEADER,
    TJS_NET_EV_HEADERS_END,
    TJS_NET_EV_DATA,
    TJS_NET_EV_TEXT,     /* WebSocket text message */
    TJS_NET_EV_BINARY,   /* WebSocket binary message */
    TJS_NET_EV_OPEN,
    TJS_NET_EV_ERROR,
    TJS_NET_EV_CLOSE,
    TJS_NET_EV_COMPLETE,
    TJS_NET_EV_DRAIN,
} tjs_net_ev_type;

typedef struct tjs_net_ev {
    struct tjs_net_ev *next;
    tjs_net_ev_type type;
    int status;
    int code;
    char *a;
    char *b;
    uint8_t *data;
    size_t len;
} tjs_net_ev;

typedef struct {
    uv_mutex_t lock;
    tjs_net_ev *head;
    tjs_net_ev *tail;
} tjs_net_queue;

void tjs_net_queue_init(tjs_net_queue *queue);
void tjs_net_queue_free(tjs_net_queue *queue);
tjs_net_ev *tjs_net_queue_take_all(tjs_net_queue *queue);
void tjs_net_queue_push(tjs_net_queue *queue, tjs_net_ev *ev);
void tjs_net_ev_free(tjs_net_ev *ev);

tjs_net_ev *tjs_net_ev_new(tjs_net_ev_type type);
tjs_net_ev *tjs_net_ev_str(tjs_net_ev_type type, const char *a, const char *b);
tjs_net_ev *tjs_net_ev_data(tjs_net_ev_type type, const void *data, size_t len);
void tjs_net_queue_status(tjs_net_queue *queue, tjs_net_ev_type type, int status);
void tjs_net_queue_key(tjs_net_queue *queue, tjs_net_ev_type type, int code,
                       const char *a, const char *b);
void tjs_net_queue_data(tjs_net_queue *queue, tjs_net_ev_type type,
                        const void *data, size_t len);
void tjs_net_queue_complete(tjs_net_queue *queue, const char *error,
                            const char *reason);

#ifdef __cplusplus
}
#endif

#endif /* TJS_NET_H */
