/*
 * Selected libuv upstream tests for EwokOS.
 *
 * Each test runs in a fresh process (fork + execv of this binary with
 * --child) so libuv's process-global state, including uv_library_shutdown,
 * cannot leak between tests.  EwokOS does not propagate exit codes through
 * waitpid(), so the child writes its result to a small file instead.
 */

/*
 * Include EwokOS/POSIX headers first: task.h defines UNUSED as an attribute
 * macro, while <procinfo.h> (pulled in by <poll.h>) declares an enum constant
 * with that name.
 */
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "task.h"

#define UV_TEST_LIST(X) \
    X(loop_alive) \
    X(loop_close) \
    X(loop_instant_close) \
    X(loop_stop) \
    X(loop_stop_before_run) \
    X(loop_update_time) \
    X(loop_backend_timeout) \
    X(timer) \
    X(timer_start_twice) \
    X(timer_init) \
    X(timer_order) \
    X(timer_zero_timeout) \
    X(timer_huge_timeout) \
    X(timer_huge_repeat) \
    X(timer_run_once) \
    X(timer_is_closing) \
    X(timer_null_callback) \
    X(timer_early_check) \
    X(timer_no_double_call_once) \
    X(timer_no_double_call_nowait) \
    X(timer_no_run_on_unref) \
    X(async) \
    X(random_sync) \
    X(random_async) \
    X(thread_create) \
    X(thread_local_storage) \
    X(thread_stack_size) \
    X(thread_stack_size_explicit) \
    X(thread_detach) \
    X(fs_copyfile) \
    X(fs_readdir_empty_dir) \
    X(fs_readdir_non_existing_dir) \
    X(fs_readdir_file) \
    X(fs_readdir_non_empty_dir) \
    X(tcp_bind_error_addrnotavail_1) \
    X(tcp_bind_error_fault) \
    X(tcp_bind_error_inval) \
    X(tcp_bind_localhost_ok) \
    X(tcp_bind_invalid_flags) \
    X(tcp_listen_without_bind) \
    X(tcp_bind_writable_flags) \
    X(tcp_bind_or_listen_error_after_close) \
    X(tcp_flags) \
    X(tcp_open_twice) \
    X(tcp_open_bound) \
    X(tcp_echo_self) \
    X(tcp_echo_multi) \
    X(udp_bind) \
    X(udp_send_and_recv) \
    X(udp_connect)

#define TEST_DECL(name) extern int run_test_##name(void);
UV_TEST_LIST(TEST_DECL)

#define TEST_ENTRY(name) { #name, run_test_##name },

static uv_tcp_t echo_server;
static uv_tcp_t echo_client;
static uv_tcp_t echo_peer;
static uv_connect_t echo_connect_req;
static uv_write_t echo_write_req;
static int echo_client_ok;
static int echo_server_ok;

static void echo_close_cb(uv_handle_t* handle) {
    (void)handle;
}

static void echo_write_cb(uv_write_t* req, int status) {
    (void)req;
    ASSERT_OK(status);
}

static void echo_alloc_cb(uv_handle_t* handle, size_t suggested, uv_buf_t* buf) {
    (void)handle;
    buf->base = malloc(suggested);
    buf->len = suggested;
}

static void echo_client_read_cb(uv_stream_t* stream, ssize_t nread,
                                const uv_buf_t* buf) {
    (void)stream;
    if (nread > 0) {
        ASSERT_EQ(4, nread);
        ASSERT_EQ(0, memcmp(buf->base, "ping", 4));
        echo_client_ok = 1;
        uv_close((uv_handle_t*)&echo_client, echo_close_cb);
        uv_close((uv_handle_t*)&echo_peer, echo_close_cb);
        uv_close((uv_handle_t*)&echo_server, echo_close_cb);
    } else if (nread < 0) {
        ASSERT_EQ(UV_EOF, nread);
    }
    free(buf->base);
}

static void echo_server_read_cb(uv_stream_t* stream, ssize_t nread,
                                const uv_buf_t* buf) {
    uv_write_t* req;
    uv_buf_t out;

    if (nread > 0) {
        req = malloc(sizeof(*req));
        out.base = malloc((size_t)nread);
        out.len = (size_t)nread;
        memcpy(out.base, buf->base, (size_t)nread);
        ASSERT_OK(uv_write(req, stream, &out, 1, echo_write_cb));
        echo_server_ok = 1;
    } else if (nread < 0) {
        ASSERT_EQ(UV_EOF, nread);
    }
    free(buf->base);
}

static void echo_connection_cb(uv_stream_t* server, int status) {
    struct sockaddr_in local;
    struct sockaddr_in peer;
    int len;

    ASSERT_OK(status);
    ASSERT_OK(uv_tcp_init(uv_default_loop(), &echo_peer));
    ASSERT_OK(uv_accept(server, (uv_stream_t*)&echo_peer));

    len = sizeof(local);
    ASSERT_OK(uv_tcp_getsockname(&echo_peer, (struct sockaddr*)&local, &len));
    ASSERT_EQ(AF_INET, local.sin_family);
    ASSERT_EQ(19231, ntohs(local.sin_port));

    len = sizeof(peer);
    ASSERT_OK(uv_tcp_getpeername(&echo_peer, (struct sockaddr*)&peer, &len));
    ASSERT_EQ(AF_INET, peer.sin_family);
    ASSERT_NE(0, ntohs(peer.sin_port));

    ASSERT_OK(uv_read_start((uv_stream_t*)&echo_peer,
                            echo_alloc_cb,
                            echo_server_read_cb));
}

static void echo_connect_cb(uv_connect_t* req, int status) {
    struct sockaddr_in local;
    struct sockaddr_in peer;
    uv_buf_t buf;
    int len;

    ASSERT_OK(status);
    ASSERT_PTR_EQ(req, &echo_connect_req);

    len = sizeof(local);
    ASSERT_OK(uv_tcp_getsockname(&echo_client, (struct sockaddr*)&local, &len));
    ASSERT_EQ(AF_INET, local.sin_family);
    ASSERT_NE(0, ntohs(local.sin_port));

    len = sizeof(peer);
    ASSERT_OK(uv_tcp_getpeername(&echo_client, (struct sockaddr*)&peer, &len));
    ASSERT_EQ(AF_INET, peer.sin_family);
    ASSERT_EQ(19231, ntohs(peer.sin_port));

    buf = uv_buf_init((char*)"ping", 4);
    ASSERT_OK(uv_write(&echo_write_req, (uv_stream_t*)&echo_client,
                       &buf, 1, echo_write_cb));
    ASSERT_OK(uv_read_start((uv_stream_t*)&echo_client,
                            echo_alloc_cb,
                            echo_client_read_cb));
}

int run_test_tcp_echo_self(void) {
    struct sockaddr_in addr;
    uv_loop_t* loop;

    loop = uv_default_loop();
    ASSERT_OK(uv_ip4_addr("127.0.0.1", 19231, &addr));
    ASSERT_OK(uv_tcp_init(loop, &echo_server));
    ASSERT_OK(uv_tcp_bind(&echo_server, (const struct sockaddr*)&addr, 0));
    ASSERT_OK(uv_listen((uv_stream_t*)&echo_server, 8, echo_connection_cb));

    ASSERT_OK(uv_tcp_init(loop, &echo_client));
    ASSERT_OK(uv_tcp_connect(&echo_connect_req, &echo_client,
                             (const struct sockaddr*)&addr, echo_connect_cb));

    ASSERT_OK(uv_run(loop, UV_RUN_DEFAULT));
    ASSERT_EQ(1, echo_server_ok);
    ASSERT_EQ(1, echo_client_ok);

    MAKE_VALGRIND_HAPPY(loop);
    return 0;
}


#define MULTI_CONNS 5
static uv_tcp_t multi_server;
static uv_tcp_t multi_clients[MULTI_CONNS];
static uv_tcp_t multi_peers[MULTI_CONNS];
static uv_connect_t multi_connects[MULTI_CONNS];
static uv_write_t multi_writes[MULTI_CONNS];
static char multi_bytes[MULTI_CONNS];
static int multi_connected;
static int multi_echoed;
static int multi_accepts;

static void multi_close_cb(uv_handle_t* handle) { (void)handle; }

static void multi_alloc_cb(uv_handle_t* handle, size_t suggested, uv_buf_t* buf) {
    (void)handle;
    buf->base = malloc(suggested);
    buf->len = suggested;
}

static void multi_client_read_cb(uv_stream_t* stream, ssize_t nread,
                                 const uv_buf_t* buf) {
    intptr_t idx = (intptr_t)stream->data;
    if (nread > 0) {
        ASSERT_EQ(1, nread);
        ASSERT_EQ((char)('a' + idx), buf->base[0]);
        multi_echoed++;
        uv_close((uv_handle_t*)stream, multi_close_cb);
        if (multi_echoed == MULTI_CONNS)
            uv_close((uv_handle_t*)&multi_server, multi_close_cb);
    } else if (nread < 0) {
        ASSERT_EQ(UV_EOF, nread);
    }
    free(buf->base);
}

static void multi_peer_read_cb(uv_stream_t* stream, ssize_t nread,
                               const uv_buf_t* buf) {
    if (nread > 0) {
        uv_buf_t out = uv_buf_init(malloc((size_t)nread), (unsigned)nread);
        uv_write_t* req = malloc(sizeof(*req));
        memcpy(out.base, buf->base, (size_t)nread);
        ASSERT_OK(uv_write(req, stream, &out, 1, NULL));
    } else if (nread < 0) {
        uv_close((uv_handle_t*)stream, multi_close_cb);
    }
    free(buf->base);
}

static void multi_connection_cb(uv_stream_t* server, int status) {
    uv_tcp_t* peer;
    int idx;
    ASSERT_OK(status);
    idx = multi_accepts++;
    ASSERT_LT(idx, MULTI_CONNS);
    peer = &multi_peers[idx];
    ASSERT_OK(uv_tcp_init(uv_default_loop(), peer));
    ASSERT_OK(uv_accept(server, (uv_stream_t*)peer));
    ASSERT_OK(uv_read_start((uv_stream_t*)peer, multi_alloc_cb,
                            multi_peer_read_cb));
}

static void multi_connect_cb(uv_connect_t* req, int status) {
    intptr_t idx = (intptr_t)req->handle->data;
    uv_buf_t buf;
    ASSERT_OK(status);
    multi_connected++;
    multi_bytes[idx] = (char)('a' + idx);
    buf = uv_buf_init(&multi_bytes[idx], 1);
    ASSERT_OK(uv_write(&multi_writes[idx], req->handle, &buf, 1, NULL));
    ASSERT_OK(uv_read_start(req->handle, multi_alloc_cb,
                            multi_client_read_cb));
}

int run_test_tcp_echo_multi(void) {
    struct sockaddr_in addr;
    uv_loop_t* loop;
    int i;

    loop = uv_default_loop();
    ASSERT_OK(uv_ip4_addr("127.0.0.1", 19232, &addr));
    ASSERT_OK(uv_tcp_init(loop, &multi_server));
    ASSERT_OK(uv_tcp_bind(&multi_server, (const struct sockaddr*)&addr, 0));
    ASSERT_OK(uv_listen((uv_stream_t*)&multi_server, 16,
                        multi_connection_cb));

    for (i = 0; i < MULTI_CONNS; i++) {
        ASSERT_OK(uv_tcp_init(loop, &multi_clients[i]));
        multi_clients[i].data = (void*)(intptr_t)i;
        multi_connects[i].data = NULL;
        ASSERT_OK(uv_tcp_connect(&multi_connects[i], &multi_clients[i],
                                 (const struct sockaddr*)&addr,
                                 multi_connect_cb));
    }

    ASSERT_OK(uv_run(loop, UV_RUN_DEFAULT));
    ASSERT_EQ(MULTI_CONNS, multi_connected);
    ASSERT_EQ(MULTI_CONNS, multi_echoed);
    ASSERT_EQ(MULTI_CONNS, multi_accepts);

    MAKE_VALGRIND_HAPPY(loop);
    return 0;
}

static const struct {
    const char* name;
    int (*fn)(void);
} tests[] = {
    UV_TEST_LIST(TEST_ENTRY)
};

#define UVTEST_DIR "/tmp/uvtests"
#define UVTEST_RESULT UVTEST_DIR "/.uvtest-result"

static void setup_workdir(void) {
    int fd;

    if (mkdir(UVTEST_DIR, 0777) != 0 && errno != EEXIST)
        return;
    if (chdir(UVTEST_DIR) != 0)
        return;
    (void)mkdir("test", 0777);
    (void)mkdir("test/fixtures", 0777);

    fd = open("test/fixtures/load_error.node",
              O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0) {
        (void)write(fd, "0123456", 7);
        close(fd);
    }
    fd = open("test/fixtures/empty_file",
              O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0)
        close(fd);
}

static int find_test(const char* name) {
    size_t i;

    for (i = 0; i < ARRAY_SIZE(tests); i++) {
        if (strcmp(tests[i].name, name) == 0)
            return (int)i;
    }
    return -1;
}

static int write_result(int rc) {
    int fd;

    fd = open(UVTEST_RESULT, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0)
        return -1;
    (void)write(fd, &rc, sizeof(rc));
    close(fd);
    return 0;
}

static int read_result(void) {
    int fd;
    int rc = -1;
    ssize_t n;

    fd = open(UVTEST_RESULT, O_RDONLY);
    if (fd < 0)
        return -1;
    n = read(fd, &rc, sizeof(rc));
    close(fd);
    return n == sizeof(rc) ? rc : -1;
}

static int run_child(const char* name) {
    int idx;

    setup_workdir();
    idx = find_test(name);
    if (idx < 0)
        return 2;
    return tests[idx].fn();
}

static int run_all(const char* self) {
    int failed = 0;
    int passed = 0;
    int skipped = 0;
    size_t i;

    for (i = 0; i < ARRAY_SIZE(tests); i++) {
        char* argv[4];
        pid_t pid;
        int status;
        int done;
        int rc;
        int waited;

        printf("UVTEST START %s\n", tests[i].name);
        fflush(NULL);
        (void)unlink(UVTEST_RESULT);

        pid = fork();
        if (pid == 0) {
            argv[0] = (char*)self;
            argv[1] = (char*)"--child";
            argv[2] = (char*)tests[i].name;
            argv[3] = NULL;
            execv(self, argv);
            _exit(127);
        }
        if (pid < 0) {
            printf("UVTEST FAIL %s (fork failed)\n", tests[i].name);
            failed++;
            continue;
        }

        done = 0;
        status = 0;
        for (waited = 0; waited < 60000; waited += 100) {
            pid_t w = waitpid(pid, &status, WNOHANG);
            if (w == pid) {
                done = 1;
                break;
            }
            if (w < 0)
                break;
            usleep(100000);
        }
        if (!done) {
            kill(pid, SIGKILL);
            (void)waitpid(pid, &status, 0);
            printf("UVTEST FAIL %s (timeout)\n", tests[i].name);
            failed++;
            continue;
        }

        rc = read_result();
        if (rc == TEST_OK) {
            printf("UVTEST OK %s\n", tests[i].name);
            passed++;
        } else if (rc == TEST_SKIP) {
            printf("UVTEST SKIP %s\n", tests[i].name);
            skipped++;
        } else if (rc < 0) {
            printf("UVTEST FAIL %s (child aborted)\n", tests[i].name);
            failed++;
        } else {
            printf("UVTEST FAIL %s (exit %d)\n", tests[i].name, rc);
            failed++;
        }
    }

    printf("UVTEST SUMMARY passed=%d failed=%d skipped=%d\n",
           passed, failed, skipped);
    return failed == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    char self[PATH_MAX];
    size_t self_len = sizeof(self);
    int idx;

    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

    if (argc >= 3 && strcmp(argv[1], "--child") == 0) {
        int rc = run_child(argv[2]);
        (void)write_result(rc);
        return 0;
    }

    setup_workdir();

    if (argc > 1) {
        idx = find_test(argv[1]);
        if (idx < 0) {
            fprintf(stderr, "unknown test: %s\n", argv[1]);
            return 2;
        }
        return tests[idx].fn();
    }

    if (uv_exepath(self, &self_len) != 0) {
        strncpy(self, "/bin/uv_tests", sizeof(self) - 1);
        self[sizeof(self) - 1] = '\0';
    }

    return run_all(self);
}
