# txiki.js on EwokOS. Build with the network and XWin SDK for the target.
# See README.md for the pinned dependencies and supported modules.
PROJS_ROOT_DIR = ..
include $(PROJS_ROOT_DIR)/make.inc

# Only virt lacks a hardwares/<board>/system/make.inc for direct builds.
ifeq ($(HW),virt)
BSP_LFLAGS ?= -lbsp -larch_virt
endif

TASK = tjs
TARGET = $(SDK_DIR)/rootfs/bin/$(TASK)

DEPS_DIR ?= third_party
QUICKJS_DIR ?= $(DEPS_DIR)/quickjs-ng
LIBUV_DIR ?= $(DEPS_DIR)/libuv
TXIKI_DIR ?= $(DEPS_DIR)/txiki.js
OBJ_DIR = $(ARCH)/$(HW)/obj

# The SDK supplies sockets. Keep missing POSIX declarations and stub TLS
# types private to this build.
TJS_CFLAGS = -Icompat/include -Icompat -I$(OBJ_DIR)/txiki $(CFLAGS) \
	-std=gnu11 -D__ewokos__=1 -DNDEBUG -D_FILE_OFFSET_BITS=64 \
	-I$(QUICKJS_DIR) -I$(LIBUV_DIR)/include -I$(LIBUV_DIR)/src \
	-I$(LIBUV_DIR)/src/unix -I$(SDK_DIR)/include

TXIKI_CFLAGS = -Icompat/include -Icompat -I$(OBJ_DIR)/txiki $(CFLAGS) \
	-std=gnu11 -D__ewokos__=1 -DNDEBUG -D_FILE_OFFSET_BITS=64 \
	-DWOLFSSL_USER_SETTINGS -DMINIZ_NO_STDIO \
	-I$(SDK_DIR)/include/libwebsockets-upstream \
	-I$(TXIKI_DIR)/src -I$(TXIKI_DIR)/deps/ada -I$(TXIKI_DIR)/deps/miniz -I$(QUICKJS_DIR) \
	-I$(LIBUV_DIR)/include -I$(SDK_DIR)/include \
	-ffunction-sections -fdata-sections \
	-include compat/txiki_ewokos_config.h \
	-include compat/uv_ewokos_compat.h \
	-include compat/quickjs_ewokos_shim.h

QJS_SRCS = quickjs.c libregexp.c libunicode.c dtoa.c
QJS_OBJS = $(addprefix $(OBJ_DIR)/qjs/,$(QJS_SRCS:.c=.o))

UV_SRCS = \
	src/alloc.c \
	src/fs-common.c \
	src/fs-poll.c \
	src/idna.c \
	src/inet.c \
	src/net-common.c \
	src/random.c \
	src/strscpy.c \
	src/strtok.c \
	src/thread-common.c \
	src/threadpool.c \
	src/timer.c \
	src/uv-common.c \
	src/uv-data-getter-setters.c \
	src/version.c \
	src/unix/async.c \
	src/unix/core.c \
	src/unix/dl.c \
	src/unix/fs.c \
	src/unix/getaddrinfo.c \
	src/unix/getnameinfo.c \
	src/unix/loop-watcher.c \
	src/unix/loop.c \
	src/unix/pipe.c \
	src/unix/poll.c \
	src/unix/process.c \
	src/unix/random-devurandom.c \
	src/unix/signal.c \
	src/unix/stream.c \
	src/unix/tcp.c \
	src/unix/thread.c \
	src/unix/tty.c \
	src/unix/udp.c \
	src/unix/posix-poll.c \
	src/unix/posix-hrtime.c \
	src/unix/no-fsevents.c \
	src/unix/no-proctitle.c
UV_OBJS = $(addprefix $(OBJ_DIR)/uv/,$(UV_SRCS:.c=.o))

# Selected upstream libuv tests.  The runner forks once per test, so tests
# that call uv_library_shutdown() do not poison the next one.
UV_TEST_FILES = \
	test-loop-alive.c \
	test-loop-close.c \
	test-loop-stop.c \
	test-loop-time.c \
	test-timer.c \
	test-async.c \
	test-random.c \
	test-thread.c \
	test-fs-copyfile.c \
	test-fs-readdir.c \
	test-tcp-bind-error.c \
	test-tcp-flags.c \
	test-tcp-open.c \
	test-udp-bind.c \
	test-udp-send-and-recv.c \
	test-udp-connect.c
UV_TEST_OBJS = $(OBJ_DIR)/uv-tests/uv_test_main.o \
	$(addprefix $(OBJ_DIR)/uv-tests/libuv/,$(UV_TEST_FILES:.c=.o))
UV_TESTS = $(OBJ_DIR)/uv-tests/uv_tests

COMPAT_OBJS = \
	$(OBJ_DIR)/compat/uv_ewokos_glue.o \
	$(OBJ_DIR)/compat/uv_ewokos_stubs.o

# Upstream txiki.js sources.  HttpClient, HttpServer, WebSocket, lws-evlib
# and lws-utils link against libwebsockets-upstream; cacert.c supplies the
# embedded Mozilla CA bundle, and mod_miniz/mod_posix-socket are built.
# Excluded: ed25519.c, mod_hashing.c, mod_tls.c, webcrypto.c, and the
# optional wasm/sqlite/ffi modules.
TXIKI_SRCS = \
	src/builtins.c \
	src/error.c \
	src/eval.c \
	src/mem.c \
	src/modules.c \
	src/tbuf.c \
	src/signals.c \
	src/text-coding.c \
	src/timers.c \
	src/utils.c \
	src/version.c \
	src/vm.c \
	src/worker.c \
	src/mod_channel.c \
	src/mod_dns.c \
	src/mod_engine.c \
	src/mod_fs.c \
	src/mod_fswatch.c \
	src/mod_os.c \
	src/mod_posix-socket.c \
	src/mod_miniz.c \
	src/mod_process.c \
	src/mod_streams.c \
	src/mod_sys.c \
	src/mod_udp.c \
	src/url.c \
	src/cacert.c \
	src/lws-evlib.c \
	src/lws-utils.c \
	src/httpclient.c \
	src/httpserver.c \
	src/ws.c \
	deps/miniz/miniz.c \
	src/bundles/c/core/core.c \
	src/bundles/c/core/polyfills.c \
	src/bundles/c/core/run-main.c \
	src/bundles/c/core/run-repl.c \
	src/bundles/c/core/worker-bootstrap.c \
	src/cli.c
TXIKI_OBJS = $(addprefix $(OBJ_DIR)/txiki/,$(TXIKI_SRCS:.c=.o))

# EwokOS-native sources.  fetch/WebSocket now use upstream lws;
# txiki_net.c/txiki_httpclient.c/txiki_ws.c are kept as a fallback, while
# txiki_hashing.c still provides tjs:hashing and mod_xwin.c binds tjs.xwin.
NET_SRCS = src/txiki_net.c src/txiki_hashing.c src/mod_xwin.c
NET_OBJS = $(addprefix $(OBJ_DIR)/net/,$(notdir $(NET_SRCS:.c=.o)))
TXIKI_STUB_OBJ = $(OBJ_DIR)/txiki_netless_stubs.o
TXIKI_VERSION_H = $(OBJ_DIR)/txiki/version.h

# txiki.js bundles the Ada URL parser as a C++20 library (deps/ada).  EWOK_STL
# is C++14, so build ada.cpp against the toolchain's libstdc++ headers instead;
# only its C entry points are referenced from C code.  The object uses no
# exceptions or RTTI, which keeps the pulled-in runtime small.
ADA_OBJ = $(OBJ_DIR)/ada/ada.o
ADA_CXXFLAGS = -march=armv8-a -mno-outline-atomics -O2 -std=c++20 \
	-fno-exceptions -fno-rtti -fno-use-cxa-atexit \
	-fno-builtin-memcpy -fno-builtin-memmove -fno-builtin-memset \
	-ffunction-sections -fdata-sections -DNDEBUG \
	-I$(TXIKI_DIR)/deps/ada

OBJS = $(QJS_OBJS) $(UV_OBJS) $(COMPAT_OBJS) $(TXIKI_OBJS) $(NET_OBJS) \
	$(ADA_OBJ) $(TXIKI_STUB_OBJ)

LIBGCC := $(shell $(CC) -print-libgcc-file-name)
LIBSTDCXX := $(shell $(CXX) -print-file-name=libstdc++.a)

all: deps-check $(TARGET)

deps-check:
	@if [ ! -f "$(QUICKJS_DIR)/quickjs.c" ]; then \
		echo "missing $(QUICKJS_DIR); run ./scripts/fetch_deps.sh"; exit 1; \
	fi
	@if [ ! -f "$(LIBUV_DIR)/include/uv.h" ]; then \
		echo "missing $(LIBUV_DIR); run ./scripts/fetch_deps.sh"; exit 1; \
	fi
	@if [ ! -f "$(TXIKI_DIR)/src/vm.c" ]; then \
		echo "missing $(TXIKI_DIR); run ./scripts/fetch_deps.sh"; exit 1; \
	fi
	@if [ ! -f "$(TXIKI_DIR)/deps/ada/ada.cpp" ]; then \
		echo "missing $(TXIKI_DIR)/deps/ada; use a full txiki.js checkout"; exit 1; \
	fi
	@if ! grep -q "__ewokos__" "$(LIBUV_DIR)/include/uv.h"; then \
		echo "libuv is not EwokOS-patched; run ./scripts/fetch_deps.sh"; exit 1; \
	fi
	@if ! grep -q "__ewokos__" "$(TXIKI_DIR)/src/vm.c"; then \
		echo "txiki.js is not EwokOS-patched; run ./scripts/fetch_deps.sh"; exit 1; \
	fi
	@if ! grep -q "tjs__mod_xwin_init" "$(TXIKI_DIR)/src/vm.c"; then \
		echo "missing txiki.js XWin binding; update the EwokOS patch"; exit 1; \
	fi
	@if [ ! -f "$(SDK_DIR)/lib/libx.a" ]; then \
		echo "missing XWin in $(SDK_DIR); build the target x_sys first"; exit 1; \
	fi
	@if [ ! -f "$(SDK_DIR)/lib/libwebsockets-upstream.a" ] || \
	    [ ! -f "$(SDK_DIR)/include/libwebsockets-upstream/libwebsockets.h" ]; then \
		echo "missing libwebsockets-upstream; build system/network/libs first"; exit 1; \
	fi
	@if [ ! -f "$(SDK_DIR)/lib/libwolfssl.a" ] || [ ! -f "$(SDK_DIR)/include/wolfssl/ssl.h" ]; then \
		echo "missing wolfSSL in $(SDK_DIR); build the SDK network libs (e.g. make -C porting.qemu/system x_sys)"; exit 1; \
	fi

$(TARGET): $(OBJS)
	@mkdir -p $(dir $(TARGET))
	$(LD) -Ttext=100 --gc-sections $(OBJS) -o $(TARGET) \
		$(LDFLAGS) \
		--start-group -lsocket -lewoksys -lc -lgloss -lm -lwolfssl -lwebsockets-upstream \
		-lx -ltinyjson $(EWOK_LIB_GRAPH) \
		$(LIBSTDCXX) --end-group \
		$(LIBGCC)

$(TXIKI_VERSION_H): $(TXIKI_DIR)/src/version.h.in
	@mkdir -p $(dir $@)
	sed -e 's/@TJS__VERSION_MAJOR@/26/' \
	    -e 's/@TJS__VERSION_MINOR@/11/' \
	    -e 's/@TJS__VERSION_PATCH@/0/' \
	    -e 's/@TJS__VERSION_SUFFIX@//' $< > $@

$(TXIKI_OBJS): $(TXIKI_VERSION_H)

$(OBJ_DIR)/qjs/%.o: $(QUICKJS_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(TJS_CFLAGS) -include compat/quickjs_ewokos_shim.h -c $< -o $@

$(OBJ_DIR)/uv/%.o: $(LIBUV_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(TJS_CFLAGS) -include compat/uv_ewokos_compat.h \
		-ffunction-sections -fdata-sections -c $< -o $@

$(OBJ_DIR)/compat/%.o: compat/%.c
	@mkdir -p $(dir $@)
	$(CC) $(TJS_CFLAGS) -include compat/uv_ewokos_compat.h \
		-ffunction-sections -fdata-sections -c $< -o $@

$(OBJ_DIR)/txiki/%.o: $(TXIKI_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(TXIKI_CFLAGS) -c $< -o $@

$(ADA_OBJ): $(TXIKI_DIR)/deps/ada/ada.cpp $(TXIKI_DIR)/deps/ada/ada.h \
		$(TXIKI_DIR)/deps/ada/ada_c.h
	@mkdir -p $(dir $@)
	$(CXX) $(ADA_CXXFLAGS) -c $< -o $@

$(TXIKI_STUB_OBJ): src/txiki_netless_stubs.c $(TXIKI_VERSION_H)
	@mkdir -p $(dir $@)
	$(CC) $(TXIKI_CFLAGS) -c $< -o $@

$(OBJ_DIR)/net/%.o: src/%.c $(TXIKI_VERSION_H)
	@mkdir -p $(dir $@)
	$(CC) $(TXIKI_CFLAGS) -c $< -o $@

UV_TEST_CFLAGS = $(TJS_CFLAGS) -I$(LIBUV_DIR)/test -Itests/libuv \
	-D__unix__=1 -D__POSIX__=1 -ffunction-sections -fdata-sections \
	-include compat/uv_ewokos_compat.h

uv-tests: deps-check $(UV_TESTS)

uv-tests-install: uv-tests
	@mkdir -p $(SDK_DIR)/rootfs/bin
	cp $(UV_TESTS) $(SDK_DIR)/rootfs/bin/uv_tests

# Install the JS smoke tests under /home/root in the guest rootfs.
js-tests-install:
	@mkdir -p $(SDK_DIR)/rootfs/home/root
	cp tests/*.js $(SDK_DIR)/rootfs/home/root/

# Demo game: world-readable in /bin so the graphical (misa) session can run it.
snake-install:
	@mkdir -p $(SDK_DIR)/rootfs/bin
	cp tests/snake.js $(SDK_DIR)/rootfs/bin/snake.js

$(UV_TESTS): $(UV_TEST_OBJS) $(UV_OBJS) $(COMPAT_OBJS)
	@mkdir -p $(dir $@)
	$(LD) -Ttext=100 --gc-sections $(UV_TEST_OBJS) $(UV_OBJS) \
		$(COMPAT_OBJS) -o $@ \
		$(LDFLAGS) \
		--start-group -lsocket -lewoksys -lc -lgloss -lm -lopenlibm --end-group \
		$(LIBGCC)

$(OBJ_DIR)/uv-tests/uv_test_main.o: tests/libuv/uv_test_main.c
	@mkdir -p $(dir $@)
	$(CC) $(UV_TEST_CFLAGS) -c $< -o $@

$(OBJ_DIR)/uv-tests/libuv/%.o: $(LIBUV_DIR)/test/%.c
	@mkdir -p $(dir $@)
	$(CC) $(UV_TEST_CFLAGS) -c $< -o $@

fetch:
	sh scripts/fetch_deps.sh

-include $(OBJS:.o=.d) $(UV_TEST_OBJS:.o=.d)

clean:
	rm -rf $(OBJ_DIR) $(TARGET)

.PHONY: all deps-check fetch clean uv-tests uv-tests-install js-tests-install snake-install
