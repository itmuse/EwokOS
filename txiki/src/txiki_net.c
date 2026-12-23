/*
 * Socket + wolfSSL transport for the EwokOS txiki network modules.
 * See txiki_net.h for the ownership model.
 */

#include "private.h"
#include "txiki_net.h"
#include "cacert.h"
#include "mem.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include <wolfssl/wolfcrypt/settings.h>
#include <wolfssl/ssl.h>
#include <wolfssl/wolfio.h>

#define TJS_NET_POLL_SLICE_MS 100
#define TJS_NET_CA_MAX (1024 * 1024)

static uv_once_t tjs_net_once = UV_ONCE_INIT;
static uv_mutex_t tls_lock;
/* Process-wide contexts for the embedded CA bundle / insecure mode.  wolfSSL
 * contexts are safe to reuse across SSL objects; sharing avoids reparsing the
 * 220 KiB Mozilla bundle on every HTTPS connection.  Protected by tls_lock. */
static WOLFSSL_CTX *shared_verified_ctx;
static WOLFSSL_CTX *shared_insecure_ctx;

static void tjs_net_init_once(void) {
    wolfSSL_Init();
    uv_mutex_init(&tls_lock);
}

void tjs_net_global_init(void) {
    uv_once(&tjs_net_once, tjs_net_init_once);
}

/* ------------------------------------------------------------------ */
/* Small helpers                                                       */
/* ------------------------------------------------------------------ */

uint64_t tjs_net_now_ms(void) {
    return uv_hrtime() / 1000000ULL;
}

uint32_t tjs_net_random_u32(void) {
    static _Atomic uint64_t state;
    uint64_t s = atomic_load_explicit(&state, memory_order_relaxed);
    if (s == 0) {
        s = uv_hrtime() ^ ((uint64_t)getpid() << 32) ^ (uintptr_t)&state;
        if (s == 0)
            s = 0x9e3779b97f4a7c15ULL;
    }
    /* SplitMix64: no global lock, enough for WebSocket masks. */
    s ^= s >> 30;
    s *= 0xbf58476d1ce4e5b9ULL;
    s ^= s >> 27;
    s *= 0x94d049bb133111ebULL;
    s ^= s >> 31;
    atomic_store_explicit(&state, s, memory_order_relaxed);
    return (uint32_t)(s >> 32);
}

void tjs_net_buf_init(tjs_net_buf *buf) {
    buf->data = NULL;
    buf->len = 0;
    buf->cap = 0;
}

void tjs_net_buf_free(tjs_net_buf *buf) {
    tjs__free(buf->data);
    buf->data = NULL;
    buf->len = 0;
    buf->cap = 0;
}

int tjs_net_buf_append(tjs_net_buf *buf, const void *data, size_t len) {
    size_t need = buf->len + len + 1;

    if (need > buf->cap) {
        size_t cap = buf->cap ? buf->cap : 256;
        while (cap < need)
            cap *= 2;
        uint8_t *p = tjs__realloc(buf->data, cap);
        if (p == NULL)
            return -1;
        buf->data = p;
        buf->cap = cap;
    }
    if (len > 0)
        memcpy(buf->data + buf->len, data, len);
    buf->len += len;
    buf->data[buf->len] = '\0';
    return 0;
}

int tjs_net_buf_append_str(tjs_net_buf *buf, const char *str) {
    return tjs_net_buf_append(buf, str, strlen(str));
}

int tjs_net_buf_printf(tjs_net_buf *buf, const char *fmt, ...) {
    char tmp[512];
    va_list ap;
    va_list ap2;
    int n;

    va_start(ap, fmt);
    va_copy(ap2, ap);
    n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0) {
        va_end(ap2);
        return -1;
    }
    if ((size_t)n < sizeof(tmp)) {
        va_end(ap2);
        return tjs_net_buf_append(buf, tmp, (size_t)n);
    }

    /* A long header (Authorization, Cookie, ...) outgrew the fast path. */
    char *big = tjs__malloc((size_t)n + 1);
    if (big == NULL) {
        va_end(ap2);
        return -1;
    }
    int m = vsnprintf(big, (size_t)n + 1, fmt, ap2);
    va_end(ap2);
    if (m < 0) {
        tjs__free(big);
        return -1;
    }
    int r = tjs_net_buf_append(buf, big, (size_t)m);
    tjs__free(big);
    return r;
}

/* ------------------------------------------------------------------ */
/* URL parsing                                                         */
/* ------------------------------------------------------------------ */

void tjs_net_url_free(tjs_net_url *url) {
    if (url == NULL)
        return;
    tjs__free(url->scheme);
    tjs__free(url->host);
    tjs__free(url->path);
    memset(url, 0, sizeof(*url));
}

static char *dup_lower(const char *s, size_t len) {
    char *p = tjs__malloc(len + 1);
    if (p == NULL)
        return NULL;
    for (size_t i = 0; i < len; i++) {
        char c = s[i];
        p[i] = (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c;
    }
    p[len] = '\0';
    return p;
}

int tjs_net_url_parse(const char *url, tjs_net_url *out) {
    memset(out, 0, sizeof(*out));
    if (url == NULL)
        return -1;

    const char *sep = strstr(url, "://");
    if (sep == NULL)
        return -1;

    size_t slen = (size_t)(sep - url);
    char *scheme = dup_lower(url, slen);
    if (scheme == NULL)
        return -1;

    bool tls;
    int def_port;
    if (strcmp(scheme, "https") == 0 || strcmp(scheme, "wss") == 0) {
        tls = true;
        def_port = 443;
    } else if (strcmp(scheme, "http") == 0 || strcmp(scheme, "ws") == 0) {
        tls = false;
        def_port = 80;
    } else {
        tjs__free(scheme);
        return -1;
    }

    const char *authority = sep + 3;
    const char *end = authority;
    while (*end != '\0' && *end != '/' && *end != '?' && *end != '#')
        end++;

    /* Drop an optional userinfo component. */
    const char *host_start = authority;
    for (const char *p = authority; p < end; p++) {
        if (*p == '@')
            host_start = p + 1;
    }

    const char *host_end = end;
    int port = def_port;
    for (const char *p = end; p > host_start; ) {
        p--;
        if (*p == ':') {
            host_end = p;
            char portbuf[16];
            size_t n = (size_t)(end - p - 1);
            if (n == 0 || n >= sizeof(portbuf)) {
                tjs__free(scheme);
                return -1;
            }
            memcpy(portbuf, p + 1, n);
            portbuf[n] = '\0';
            char *ep = NULL;
            long v = strtol(portbuf, &ep, 10);
            if (ep == NULL || *ep != '\0' || v <= 0 || v > 65535) {
                tjs__free(scheme);
                return -1;
            }
            port = (int)v;
            break;
        }
    }

    size_t hlen = (size_t)(host_end - host_start);
    if (hlen == 0 || hlen >= 256) {
        tjs__free(scheme);
        return -1;
    }

    char *host = tjs__malloc(hlen + 1);
    if (host == NULL) {
        tjs__free(scheme);
        return -1;
    }
    memcpy(host, host_start, hlen);
    host[hlen] = '\0';

    /* Origin-form request target: path plus query, no fragment. */
    const char *path_start = end;
    if (*path_start == '\0' || *path_start == '#')
        path_start = "/";
    size_t plen = strlen(path_start);
    char *hash = memchr(path_start, '#', plen);
    if (hash != NULL)
        plen = (size_t)(hash - path_start);
    char *path = tjs__malloc(plen + 2);
    if (path == NULL) {
        tjs__free(scheme);
        tjs__free(host);
        return -1;
    }
    if (*path_start == '/') {
        memcpy(path, path_start, plen);
        path[plen] = '\0';
    } else {
        path[0] = '/';
        memcpy(path + 1, path_start, plen);
        path[plen + 1] = '\0';
    }

    out->scheme = scheme;
    out->host = host;
    out->path = path;
    out->port = port;
    out->tls = tls;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Transport                                                           */
/* ------------------------------------------------------------------ */

static void set_err(char *err, size_t errlen, const char *text) {
    if (err != NULL && errlen > 0) {
        snprintf(err, errlen, "%s", text);
    }
}

static void set_errno_err(char *err, size_t errlen, const char *prefix) {
    if (err != NULL && errlen > 0) {
        snprintf(err, errlen, "%s: %s", prefix, strerror(errno));
    }
}

/* Wait for one poll event, checking abort/timeout at human-scale slices.
 * Returns 0 ready, -2 aborted, -3 timed out, -1 poll error. */
static int wait_fd(tjs_net_conn *conn, short events, char *err, size_t errlen) {
    for (;;) {
        if (atomic_load_explicit(conn->aborted, memory_order_relaxed)) {
            set_err(err, errlen, "aborted");
            return -2;
        }

        int slice = TJS_NET_POLL_SLICE_MS;
        if (conn->deadline_ms != 0) {
            uint64_t now = tjs_net_now_ms();
            if (now >= conn->deadline_ms) {
                set_err(err, errlen, "timed out");
                return -3;
            }
            uint64_t remain = conn->deadline_ms - now;
            if (remain < (uint64_t)slice)
                slice = (int)remain;
            if (slice <= 0)
                slice = 1;
        }

        struct pollfd pfd;
        pfd.fd = conn->fd;
        pfd.events = events;
        pfd.revents = 0;
        int r = poll(&pfd, 1, slice);
        if (r > 0)
            return 0;
        if (r == 0)
            continue;
        if (errno == EINTR)
            continue;
        set_errno_err(err, errlen, "poll");
        return -1;
    }
}

static int tls_recv_cb(WOLFSSL *ssl, char *buf, int sz, void *ctx) {
    tjs_net_conn *conn = ctx;
    int fd = conn->fd;
    (void)ssl;

    for (;;) {
        int n = (int)recv(fd, buf, (size_t)sz, 0);
        if (n > 0)
            return n;
        if (n == 0)
            return WOLFSSL_CBIO_ERR_CONN_CLOSE;
        if (errno == EINTR)
            continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK)
            return WOLFSSL_CBIO_ERR_WANT_READ;
        return WOLFSSL_CBIO_ERR_GENERAL;
    }
}

static int tls_send_cb(WOLFSSL *ssl, char *buf, int sz, void *ctx) {
    tjs_net_conn *conn = ctx;
    int fd = conn->fd;
    (void)ssl;

    for (;;) {
        int n = (int)send(fd, buf, (size_t)sz, 0);
        if (n >= 0)
            return n == 0 ? WOLFSSL_CBIO_ERR_WANT_WRITE : n;
        if (errno == EINTR)
            continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK)
            return WOLFSSL_CBIO_ERR_WANT_WRITE;
        return WOLFSSL_CBIO_ERR_GENERAL;
    }
}

static char *read_ca_file(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0)
        return NULL;

    tjs_net_buf buf;
    tjs_net_buf_init(&buf);
    char chunk[4096];
    for (;;) {
        ssize_t n = read(fd, chunk, sizeof(chunk));
        if (n < 0) {
            if (errno == EINTR)
                continue;
            tjs_net_buf_free(&buf);
            close(fd);
            return NULL;
        }
        if (n == 0)
            break;
        if (buf.len + (size_t)n > TJS_NET_CA_MAX ||
            tjs_net_buf_append(&buf, chunk, (size_t)n) != 0) {
            tjs_net_buf_free(&buf);
            close(fd);
            return NULL;
        }
    }
    close(fd);
    return (char *)buf.data;
}

static int tls_handshake(tjs_net_conn *conn, char *err, size_t errlen) {
    for (;;) {
        uv_mutex_lock(&tls_lock);
        int ret = wolfSSL_connect(conn->ssl);
        int werr = ret == WOLFSSL_SUCCESS ? 0 : wolfSSL_get_error(conn->ssl, ret);
        uv_mutex_unlock(&tls_lock);
        if (ret == WOLFSSL_SUCCESS)
            return 0;

        if (werr == WOLFSSL_ERROR_WANT_READ ||
            werr == WOLFSSL_ERROR_WANT_WRITE) {
            short ev = (werr == WOLFSSL_ERROR_WANT_READ) ? POLLIN : POLLOUT;
            int r = wait_fd(conn, ev, err, errlen);
            if (r != 0)
                return r;
            continue;
        }

        char detail[128];
        wolfSSL_ERR_error_string((unsigned long)werr, detail);
        if (err != NULL && errlen > 0)
            snprintf(err, errlen, "TLS handshake failed: %s", detail);
        return -1;
    }
}

int tjs_net_connect(tjs_net_conn *conn, const char *host, int port, bool tls,
                    bool insecure, const char *ca_path, atomic_bool *aborted,
                    int timeout_ms, char *err, size_t errlen) {
    memset(conn, 0, sizeof(*conn));
    conn->fd = -1;
    conn->tls = tls;
    conn->insecure = insecure;
    conn->aborted = aborted;
    conn->timeout_ms = timeout_ms;
    if (timeout_ms > 0)
        conn->deadline_ms = tjs_net_now_ms() + (uint64_t)timeout_ms;

    char portbuf[16];
    snprintf(portbuf, sizeof(portbuf), "%d", port);

    struct addrinfo hints;
    struct addrinfo *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    int gai = getaddrinfo(host, portbuf, &hints, &res);
    if (gai != 0 || res == NULL) {
        if (err != NULL && errlen > 0)
            snprintf(err, errlen, "DNS lookup failed: %s", gai_strerror(gai));
        return -1;
    }

    int fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd < 0) {
        freeaddrinfo(res);
        set_errno_err(err, errlen, "socket");
        return -1;
    }

    int fl = fcntl(fd, F_GETFL, 0);
    if (fl >= 0)
        (void)fcntl(fd, F_SETFL, fl | O_NONBLOCK);

    int r = connect(fd, res->ai_addr, res->ai_addrlen);
    freeaddrinfo(res);
    if (r != 0) {
        if (errno != EINPROGRESS) {
            set_errno_err(err, errlen, "connect");
            close(fd);
            return -1;
        }

        r = wait_fd(&(tjs_net_conn){ .fd = fd, .aborted = aborted,
                                     .deadline_ms = conn->deadline_ms },
                    POLLOUT, err, errlen);
        if (r != 0) {
            close(fd);
            return r;
        }

        int so_error = 0;
        socklen_t slen = sizeof(so_error);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_error, &slen) != 0) {
            set_errno_err(err, errlen, "getsockopt");
            close(fd);
            return -1;
        }
        if (so_error != 0) {
            if (err != NULL && errlen > 0)
                snprintf(err, errlen, "connect: %s", strerror(so_error));
            close(fd);
            return -1;
        }
    }

    conn->fd = fd;
    if (!tls)
        return 0;

    tjs_net_global_init();

    /* wolfSSL is compiled SINGLE_THREADED; serialize every library call.
     * The lock is not held across waits, so other TLS connections can make
     * progress while one is blocked in poll(). */
    uv_mutex_lock(&tls_lock);

    bool custom_ca = !insecure && ca_path != NULL && ca_path[0] != '\0';
    if (insecure && shared_insecure_ctx != NULL) {
        conn->ctx = shared_insecure_ctx;
        conn->ctx_shared = true;
    } else if (!insecure && !custom_ca && shared_verified_ctx != NULL) {
        conn->ctx = shared_verified_ctx;
        conn->ctx_shared = true;
    }

    if (conn->ctx == NULL) {
        WOLFSSL_CTX *ctx = wolfSSL_CTX_new(wolfTLS_client_method());
        if (ctx == NULL) {
            uv_mutex_unlock(&tls_lock);
            set_err(err, errlen, "cannot create TLS context");
            tjs_net_close(conn);
            return -1;
        }

        wolfSSL_CTX_SetIORecv(ctx, tls_recv_cb);
        wolfSSL_CTX_SetIOSend(ctx, tls_send_cb);

        if (insecure) {
            wolfSSL_CTX_set_verify(ctx, WOLFSSL_VERIFY_NONE, NULL);
        } else {
            wolfSSL_CTX_set_verify(ctx, WOLFSSL_VERIFY_PEER, NULL);

            char *ca_data = NULL;
            const char *ca_pem = tjs_cacert_pem;
            size_t ca_len = tjs_cacert_pem_len;
            if (custom_ca) {
                ca_data = read_ca_file(ca_path);
                if (ca_data == NULL || ca_data[0] == '\0') {
                    tjs__free(ca_data);
                    wolfSSL_CTX_free(ctx);
                    uv_mutex_unlock(&tls_lock);
                    set_err(err, errlen, "cannot read CA bundle");
                    tjs_net_close(conn);
                    return -1;
                }
                ca_pem = ca_data;
                ca_len = strlen(ca_data);
            }

            int vr = wolfSSL_CTX_load_verify_buffer(ctx,
                                                    (const unsigned char *)ca_pem,
                                                    (long)ca_len,
                                                    WOLFSSL_FILETYPE_PEM);
            tjs__free(ca_data);
            if (vr != WOLFSSL_SUCCESS) {
                wolfSSL_CTX_free(ctx);
                uv_mutex_unlock(&tls_lock);
                set_err(err, errlen, "cannot load CA bundle");
                tjs_net_close(conn);
                return -1;
            }
        }

        conn->ctx = ctx;
        if (insecure) {
            shared_insecure_ctx = ctx;
            conn->ctx_shared = true;
        } else if (!custom_ca) {
            shared_verified_ctx = ctx;
            conn->ctx_shared = true;
        }
    }

    conn->ssl = wolfSSL_new(conn->ctx);
    if (conn->ssl == NULL) {
        uv_mutex_unlock(&tls_lock);
        set_err(err, errlen, "cannot create TLS session");
        tjs_net_close(conn);
        return -1;
    }

    wolfSSL_SetIOReadCtx(conn->ssl, conn);
    wolfSSL_SetIOWriteCtx(conn->ssl, conn);
    wolfSSL_UseSNI(conn->ssl, WOLFSSL_SNI_HOST_NAME, host,
                   (unsigned short)strlen(host));
    if (!insecure) {
        struct in_addr ip;
        if (inet_pton(AF_INET, host, &ip) == 1)
            wolfSSL_check_ip_address(conn->ssl, host);
        else
            wolfSSL_check_domain_name(conn->ssl, host);
    }
    uv_mutex_unlock(&tls_lock);

    int hr = tls_handshake(conn, err, errlen);
    if (hr != 0) {
        tjs_net_close(conn);
        return hr;
    }
    return 0;
}

ssize_t tjs_net_read(tjs_net_conn *conn, void *buf, size_t len,
                     char *err, size_t errlen) {
    if (!conn->tls) {
        for (;;) {
            int r = wait_fd(conn, POLLIN, err, errlen);
            if (r != 0)
                return r;
            ssize_t n = recv(conn->fd, buf, len, 0);
            if (n >= 0)
                return n;
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
                continue;
            set_errno_err(err, errlen, "recv");
            return -1;
        }
    }

    for (;;) {
        uv_mutex_lock(&tls_lock);
        int ret = wolfSSL_read(conn->ssl, buf, (int)len);
        int werr = ret > 0 ? 0 : wolfSSL_get_error(conn->ssl, ret);
        uv_mutex_unlock(&tls_lock);
        if (ret > 0)
            return ret;
        if (ret == 0)
            return 0;

        if (werr == WOLFSSL_ERROR_WANT_READ || werr == WOLFSSL_ERROR_WANT_WRITE) {
            short ev = (werr == WOLFSSL_ERROR_WANT_READ) ? POLLIN : POLLOUT;
            int r = wait_fd(conn, ev, err, errlen);
            if (r != 0)
                return r;
            continue;
        }
        if (werr == WOLFSSL_ERROR_ZERO_RETURN)
            return 0;

        char detail[128];
        wolfSSL_ERR_error_string((unsigned long)werr, detail);
        if (err != NULL && errlen > 0)
            snprintf(err, errlen, "TLS read failed: %s", detail);
        return -1;
    }
}

ssize_t tjs_net_write(tjs_net_conn *conn, const void *buf, size_t len,
                      char *err, size_t errlen) {
    size_t off = 0;

    while (off < len) {
        if (!conn->tls) {
            ssize_t n = send(conn->fd, (const char *)buf + off, len - off, 0);
            if (n > 0) {
                off += (size_t)n;
                continue;
            }
            if (n < 0 &&
                (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
                int r = wait_fd(conn, POLLOUT, err, errlen);
                if (r != 0)
                    return r;
                continue;
            }
            set_errno_err(err, errlen, "send");
            return -1;
        }

        uv_mutex_lock(&tls_lock);
        int ret = wolfSSL_write(conn->ssl, (const char *)buf + off,
                                (int)(len - off));
        int werr = ret > 0 ? 0 : wolfSSL_get_error(conn->ssl, ret);
        uv_mutex_unlock(&tls_lock);
        if (ret > 0) {
            off += (size_t)ret;
            continue;
        }

        if (werr == WOLFSSL_ERROR_WANT_READ || werr == WOLFSSL_ERROR_WANT_WRITE) {
            short ev = (werr == WOLFSSL_ERROR_WANT_READ) ? POLLIN : POLLOUT;
            int r = wait_fd(conn, ev, err, errlen);
            if (r != 0)
                return r;
            continue;
        }

        char detail[128];
        wolfSSL_ERR_error_string((unsigned long)werr, detail);
        if (err != NULL && errlen > 0)
            snprintf(err, errlen, "TLS write failed: %s", detail);
        return -1;
    }
    return (ssize_t)len;
}

void tjs_net_close(tjs_net_conn *conn) {
    if (conn->ssl != NULL) {
        uv_mutex_lock(&tls_lock);
        (void)wolfSSL_shutdown(conn->ssl);
        wolfSSL_free(conn->ssl);
        uv_mutex_unlock(&tls_lock);
        conn->ssl = NULL;
    }
    if (conn->ctx != NULL) {
        if (!conn->ctx_shared)
            wolfSSL_CTX_free(conn->ctx);
        conn->ctx = NULL;
    }
    if (conn->fd >= 0) {
        close(conn->fd);
        conn->fd = -1;
    }
}

/* ------------------------------------------------------------------ */
/* Event queue                                                         */
/* ------------------------------------------------------------------ */

void tjs_net_queue_init(tjs_net_queue *queue) {
    uv_mutex_init(&queue->lock);
    queue->head = NULL;
    queue->tail = NULL;
}

void tjs_net_ev_free(tjs_net_ev *ev) {
    if (ev == NULL)
        return;
    tjs__free(ev->a);
    tjs__free(ev->b);
    tjs__free(ev->data);
    tjs__free(ev);
}

void tjs_net_queue_push(tjs_net_queue *queue, tjs_net_ev *ev) {
    if (ev == NULL)
        return;
    ev->next = NULL;
    uv_mutex_lock(&queue->lock);
    if (queue->tail != NULL)
        queue->tail->next = ev;
    else
        queue->head = ev;
    queue->tail = ev;
    uv_mutex_unlock(&queue->lock);
}

tjs_net_ev *tjs_net_queue_take_all(tjs_net_queue *queue) {
    tjs_net_ev *head;

    uv_mutex_lock(&queue->lock);
    head = queue->head;
    queue->head = NULL;
    queue->tail = NULL;
    uv_mutex_unlock(&queue->lock);
    return head;
}

void tjs_net_queue_free(tjs_net_queue *queue) {
    tjs_net_ev *ev = tjs_net_queue_take_all(queue);
    while (ev != NULL) {
        tjs_net_ev *next = ev->next;
        tjs_net_ev_free(ev);
        ev = next;
    }
    uv_mutex_destroy(&queue->lock);
}

tjs_net_ev *tjs_net_ev_new(tjs_net_ev_type type) {
    tjs_net_ev *ev = tjs__mallocz(sizeof(*ev));
    if (ev != NULL)
        ev->type = type;
    return ev;
}

tjs_net_ev *tjs_net_ev_str(tjs_net_ev_type type, const char *a, const char *b) {
    tjs_net_ev *ev = tjs_net_ev_new(type);
    if (ev == NULL)
        return NULL;
    if (a != NULL)
        ev->a = tjs__strdup(a);
    if (b != NULL)
        ev->b = tjs__strdup(b);
    if ((a != NULL && ev->a == NULL) || (b != NULL && ev->b == NULL)) {
        tjs_net_ev_free(ev);
        return NULL;
    }
    return ev;
}

tjs_net_ev *tjs_net_ev_data(tjs_net_ev_type type, const void *data, size_t len) {
    tjs_net_ev *ev = tjs_net_ev_new(type);
    if (ev == NULL)
        return NULL;
    if (len > 0) {
        ev->data = tjs__malloc(len);
        if (ev->data == NULL) {
            tjs_net_ev_free(ev);
            return NULL;
        }
        memcpy(ev->data, data, len);
        ev->len = len;
    }
    return ev;
}

void tjs_net_queue_status(tjs_net_queue *queue, tjs_net_ev_type type, int status) {
    tjs_net_ev *ev = tjs_net_ev_new(type);
    if (ev == NULL)
        return;
    ev->status = status;
    tjs_net_queue_push(queue, ev);
}

void tjs_net_queue_key(tjs_net_queue *queue, tjs_net_ev_type type, int code,
                       const char *a, const char *b) {
    tjs_net_ev *ev = tjs_net_ev_str(type, a, b);
    if (ev == NULL)
        return;
    ev->code = code;
    tjs_net_queue_push(queue, ev);
}

void tjs_net_queue_data(tjs_net_queue *queue, tjs_net_ev_type type,
                        const void *data, size_t len) {
    tjs_net_ev *ev = tjs_net_ev_data(type, data, len);
    if (ev != NULL)
        tjs_net_queue_push(queue, ev);
}

void tjs_net_queue_complete(tjs_net_queue *queue, const char *error,
                            const char *reason) {
    tjs_net_queue_key(queue, TJS_NET_EV_COMPLETE, 0, error, reason);
}
