# txiki.js on EwokOS

This directory builds the real upstream [txiki.js](https://github.com/saghul/txiki.js)
runtime for EwokOS.  Networking uses upstream libwebsockets v5.1.0 (TLS via
wolfSSL) on the upstream libuv loop, through txiki's custom lws event lib.
See the [libwebsockets port notes](../../system/network/libs/libwebsockets-upstream/UPSTREAM.md)
in the parent EwokOS checkout for the networking configuration.

## What this builds today

A static `/bin/tjs` assembled from:

- **QuickJS-ng** from the EwokOS SDK. Both `nsh` and `tjs` link
  `libquickjs.a`. The parent checkout records the exact upstream release
  and EwokOS extensions in `system/basic/libs/quickjs/README.md`.
- **libuv** at `dd9f081c` (the revision txiki.js pins), with the EwokOS
  platform patch in `patches/libuv-ewokos.patch`
- **txiki.js** at `4cf1ecce`, with patches for stack sizing, decompression, file watching and XWin in
  `patches/txiki-ewokos.patch`
- the bundled **Ada URL parser** (`deps/ada`), compiled as C++20 against the
  cross toolchain's libstdc++ (EwokOS's own `EWOK_STL` is C++14)

The CLI, ES-module loader, `tjs` core object, timers, filesystem, streams,
`URL`/`URLSearchParams`, TCP/UDP, Workers/MessageChannel, child processes and
the REPL are the upstream implementations.  `fetch`, `new WebSocket`,
`http://`, `https://`, `ws://`, `wss://` and `tjs.serve` are provided by the
upstream lws modules `src/httpclient.c`, `src/httpserver.c`, `src/ws.c`,
`src/lws-evlib.c` and `src/lws-utils.c`, linked against
`libwebsockets-upstream.a`.  The older EwokOS-native stack
(`src/txiki_net.c` + `src/txiki_httpclient.c` + `src/txiki_ws.c`) is kept in
the tree as a fallback but is no longer used for fetch/WebSocket.
Workers support `SharedArrayBuffer` transfer and `Atomics` (`worker-sab.js`).
`tjs:hashing` is backed by wolfSSL (`src/txiki_hashing.c`), `CompressionStream`
and `DecompressionStream` by miniz, and `tjs:posix-socket` is the upstream
module on the EwokOS socket layer.  `fetch` decodes gzip/deflate responses
(including raw-deflate bodies labelled `deflate`) and persists cookies through
lws's Netscape cookie jar (`$TJS_HOME/cookies.txt`, normally
`/home/root/.tjs/cookies.txt`).

Still stubbed by `src/txiki_netless_stubs.c` and failing at use time:

- the generic `tjs.connect('tls', ...)` module
- `crypto.subtle` (WebCrypto)

Not built at all: WASM, SQLite and FFI (optional upstream modules).

## Upstream libwebsockets base library

A separate port of upstream libwebsockets v5.1.0 lives at
`../../system/network/libs/libwebsockets-upstream` (built as
`libwebsockets-upstream.a`).  It is intentionally independent of the minimal
`system/network/libs/libwebsockets` used by `ws_test`.  txiki links this
library for HTTP, HTTPS, WebSocket and the HTTP server; see the library’s `UPSTREAM.md`. Consumers include it with:

```make
CFLAGS += -I$(SDK_DIR)/include/libwebsockets-upstream
LDFLAGS += -lwebsockets-upstream -lwolfssl -lsocket -lewoksys -lc -lgloss
```

The library has working wolfSSL TLS, HTTP/1.1 and WSS clients, the lws HTTP
server (including WebSocket upgrades), SOCKS5 proxying and the Netscape cookie
jar.  HTTP/2 is compiled in but not yet exercised by a test server; HTTP/3 is
disabled.  The EwokOS `vfs_poll()` multi-fd backoff fix in
`system/basic/libc` is required for lws's event-driven I/O to make prompt
progress while libuv has several fds polled.

## Build

Run these commands from the EwokOS root with the AArch64 bare-metal GCC
toolchain on PATH. The first step downloads two pinned Git checkouts into
`projects/txiki/third_party/` and applies the EwokOS patches. Re-running the
script checks the pins and leaves unrelated or mismatched directories intact.

```sh
sh projects/txiki/scripts/fetch_deps.sh
make -C porting.qemu/system ARCH=aarch64 x_sys
make -C projects ARCH=aarch64 HW=virt txiki
make -C projects/txiki ARCH=aarch64 HW=virt js-tests-install uv-tests-install snake-install
```

The last line stages optional tests and the demo. The `txiki` project target
builds the upstream libwebsockets dependency explicitly. It is opt-in and
does not change the default project list. A build of the graphical SDK is
required even for console use because the binary includes the XWin binding.

For Gaokun3 use the same fetched sources with the board’s SDK.

```sh
make -C hardwares/qcom/8gen3/system ewokos="$PWD" GAOKUN3=1 x_sys
make -C projects ARCH=aarch64 HW=8gen3 txiki
make -C projects/txiki ARCH=aarch64 HW=8gen3 snake-install
```

The binaries are staged under `system/build_aarch64/<HW>/rootfs/bin`.
Use the board's normal packaging steps after staging. The two targets keep
separate objects under `projects/txiki/aarch64/<HW>/`.

For an existing SDK with QuickJS-ng and libwebsockets already installed, use
`make -C projects/txiki HW=virt` directly. To use pre-patched dependencies,
set `DEPS_DIR` or both `LIBUV_DIR` and `TXIKI_DIR` on the make
command line.

## Run in QEMU

After the virt build, stage the files and repack the root filesystem.

```sh
make -C porting.qemu/system final
make -C porting.qemu/system sd
make -C porting.qemu/kernel run-headless
```

The following transcripts illustrate expected output from the original port.
Run them from a root shell. Launch the Snake demo from a graphical session.

```text
[/dev/tty0:root]:/home/root# /bin/tjs --version
v26.11.0

[/dev/tty0:root]:/home/root# /bin/tjs eval "console.log('hi')"
hi

[/dev/tty0:root]:/home/root# /bin/tjs eval "console.log(new URL('https://example.com/a?b=1').href)"
https://example.com/a?b=1

[/dev/tty0:root]:/home/root# /bin/tjs run /home/root/hello.js
hello from tjs on EwokOS
version: 26.11.0
cwd: /home/root
timer fired
read back: stage-1 upstream ok
```

`tests/hello.js` exercises `console`, `tjs.version`, the `tjs.cwd` getter,
`setTimeout`, and the asynchronous `tjs.writeFile` / `tjs.readFile` APIs.

## Processes, signals and Workers

The stage-4 scripts can be copied to `/home/root` and run in the guest
(`make js-tests-install` does this before the rootfs image is built):

```text
[/dev/tty0:root]:/home/root# /bin/tjs run /home/root/worker-main.js
worker reply: pong:ping
worker reply: pong:ping2
worker large payload: 131072
channel reply: pong:ping
worker ok

[/dev/tty0:root]:/home/root# /bin/tjs run /home/root/process.js
spawn pid: 121
spawn status: 0 null
spawn stdout: "hello-spawn"
spawn stderr: ""
spawn error: ENOENT: no such file or directory
process ok

[/dev/tty0:root]:/home/root# /bin/tjs run /home/root/signal.js
addSignalListener: ENOSYS: function not implemented
killed status: 0 null
signal ok

[/dev/tty0:root]:/home/root# /bin/tjs run /home/root/watch.js
watch error: ENOSYS: function not implemented
watch ok

[/dev/tty0:root]:/home/root# /bin/tjs run /home/root/exec.js
hello-exec
```

- **Workers** run on a real pthread (the kernel gives every thread a 1 MiB
  stack) and exchange messages over `uv_async`; the JS stack limit is 384 KiB
  in both the main thread and workers.  A runaway recursion is caught by
  QuickJS (`RangeError` at ~516 frames) instead of overflowing the C stack.
  Structured clone, transferred ports and `MessageChannel` use the upstream
  in-process implementation.
- **`tjs.exec()`** replaces the tjs process image with the target program
  (`execvp`), so it does not return on success.
- **Child processes** go through libuv's `fork()`/`execve()` path.  There is no
  `posix_spawn()` and no `AF_UNIX` `socketpair()`; stdio pipes are created as
  ordinary pipe pairs instead.  EwokOS does not deliver `SIGCHLD`, so libuv
  runs an internal 20 ms timer that reaps children with
  `waitpid(WNOHANG)`.
- **Exit status is not observable**: EwokOS `waitpid()` always reports status
  0, so `subprocess.wait()` yields `exit_status: 0` and `term_signal: null`
  even for a killed child.  Lifecycle completion is still reliable.
- **`uv_signal` returns `ENOSYS`.**  The kernel only routes
  `SYS_SIG_STOP`/`SYS_SIG_KILL` through one process-wide entry point and has
  no `sigaction` delivery for libuv's self-pipe.  `tjs.addSignalListener()`
  therefore throws; `subprocess.kill('SIGTERM')` works because EwokOS maps
  `SIGTERM` to `SYS_SIG_KILL`.  `SIGKILL` and `SIGTERM` are the same number
  there, so txiki's name table resolves `'SIGTERM'` but not `'SIGKILL'`.
- **`tjs.watch()` throws `ENOSYS`** (`uv_fs_event` is unimplemented).

## HTTP, WebSocket and TLS

`src/httpclient.c`, `src/httpserver.c`, `src/ws.c`, `src/lws-evlib.c` and
`src/lws-utils.c` are the upstream txiki.js modules.  They run on upstream
libwebsockets v5.1.0 from
`../../system/network/libs/libwebsockets-upstream`; `lws-evlib.c` drives lws
from the libuv loop through lws's public `event_lib_custom` API.  TLS uses
wolfSSL with `WOLFSSL_USER_IO` callbacks supplied by `libwebsockets-upstream`.
Redirects, streaming bodies and `AbortController` are handled by the upstream
JS polyfills unchanged.

The self-contained tests exchange traffic on loopback:

```text
[/dev/tty0:root]:/home/root# /bin/tjs run /home/root/http-fetch.js
GET /hello: 200 hello
GET /chunked: 200 hello world
POST /echo: 200 POST ping-pong
POST /echo (stream): 200 stream-upload-body
stream abort result: AbortError
GET /redirect (manual): 302 /hello
GET /redirect: 200 http://127.0.0.1:49152/hello hello
concurrent: hello | hello world | hello
cookie header: session=abc123
cookie without credentials: none
cookie after redirect: hop=1; session=abc123
GET /gzip: 200 3200 gzip
GET /deflate: 200 3200
GET /deflate-raw: 200 3200
GET /large: 200 262144
abort result: AbortError
closed port result: TypeError
http fetch ok

[/dev/tty0:root]:/home/root# /bin/tjs run /home/root/ws-echo.js
ws server: handshake
ws open
ws text: hello ws
ws binary: 1,2,3,4
ws close: 1000 ""
websocket ok
```

TLS is exercised against a host-side test server reachable at `10.0.2.2`
(QEMU user networking) with a certificate for that IP:

```text
[/dev/tty0:root]:/home/root# /bin/tjs --tls-ca /home/root/test-ca.pem run /home/root/http-tls.js
tls insecure: 200 hello-tls
tls verified: 200 hello-tls
https ok

[/dev/tty0:root]:/home/root# /bin/tjs --tls-ca /home/root/test-ca.pem run /home/root/ws-tls.js
wss open
wss messages: hello wss | second | 9,8,7
wss close: 1000
wss ok
```

TLS details:

- Without `--tls-ca`, verified requests use the embedded Mozilla root bundle
  (`src/cacert.c`); `--tls-ca FILE` (or `TJS_CA_BUNDLE`/`SSL_CERT_FILE`)
  replaces it.  `fetch(..., { allowInsecure: true })` skips verification.
- `SIGTERM`-style signal handling is unrelated; TLS certificate checks use the
  system `time()` and need a sane clock (the `porting.qemu` RTC is).
- wolfSSL is built `SINGLE_THREADED`; the runtime serializes wolfSSL calls with
  a mutex, so concurrent HTTPS/wss sessions work but TLS work is not parallel.
- Verified and insecure `WOLFSSL_CTX` objects are cached process-wide, so the
  embedded CA bundle is parsed once rather than per connection.  A custom
  `--tls-ca` connection gets its own context (and is not cached across paths).

Current network limitations:

- HTTP/1.1 and HTTP/2 are compiled in; HTTP/3/QUIC is disabled because the
  EwokOS wolfSSL build has no QUIC method.  HTTP/2 has no test server yet.
- Streaming request bodies use chunked transfer encoding over HTTP/1.1 (h2
  DATA frames on a multiplexed connection); they are no longer buffered by
  txiki.
- Cookies use lws's Netscape cookie jar at `$TJS_HOME/cookies.txt`.  Proxy
  configuration (HTTP/HTTPS/SOCKS5) is handled by lws; `no_proxy` and
  credentials are parsed by the upstream txiki code.
- `Content-Encoding: gzip` and `deflate` are decoded by miniz; a raw-deflate
  body labelled `deflate` is detected and decoded as raw deflate.
- The generic TLS socket module (`tjs.connect('tls', ...)`) and WebCrypto are
  still stubs.

## Snake demo and the tjsXwin binding

`src/mod_xwin.c` exposes the EwokOS low-level X window API to JS as the
global `tjsXwin` object. The binding owns one window and is only available
on the main JS thread.

```js
tjsXwin.open(width, height, title);
tjsXwin.clear(argb);
tjsXwin.fillRect(x, y, w, h, argb);
tjsXwin.pixel(x, y, argb);
tjsXwin.focus();
tjsXwin.present();        // copy the canvas to the X window
tjsXwin.poll();           // next key, -1 none, -2 window closed
tjsXwin.close();
tjsXwin.size();           // { width, height }
```

`tests/snake.js` is a complete game built on it.  It is installed to
`/bin/snake.js` by `make snake-install` so the graphical `misa` session can
run it:

```sh
/bin/tjs run /bin/snake.js
```

Arrows steer, P pauses, Enter/Space restarts after game over, Esc or the window close
button quits.  Click the game window (or Alt-Tab) if keyboard focus is still
on the xterm.  Drawing is done by the JS game into a CPU ARGB canvas; the
native `on_repaint` callback copies it into the window graph, while a JS
timer pumps `tjsXwin.poll()` and the game clock on the libuv loop.

## libuv platform tests

`make uv-tests` builds `/bin/uv_tests`, a runner around selected upstream
libuv test files.  Each test runs in a fresh process (fork + execv), so
`uv_library_shutdown()` and other process-global state cannot leak between
tests.  The runner sets up `/tmp/uvtests` with the fixtures used by the fs
tests and writes the result to `UVTEST SUMMARY`.

```sh
make uv-tests
make uv-tests-install        # installs SDK_DIR/rootfs/bin/uv_tests
make -C ../../porting.qemu/system final
make -C ../../porting.qemu/system sd
```

In the guest:

```text
[/dev/tty0:root]:/home/root# /bin/uv_tests
UVTEST START loop_alive
UVTEST OK loop_alive
...
UVTEST SUMMARY passed=50 failed=0 skipped=0
```

The selected set covers loop, timer, async, random, thread/threadpool, fs
(copyfile and directory enumeration), TCP bind/open/rebind, a self-contained
TCP echo test with `getsockname`/`getpeername`, a five-connection concurrent
echo test, and UDP bind/send/connect.  Tests that need the upstream
echo-server helper process, IPv6, symlinks, or option semantics EwokOS does
not implement are intentionally excluded.

`tests/net-tcp.js` exercises the JS TCP API end to end inside the guest:

```text
[/dev/tty0:root]:/home/root# /bin/tjs run /home/root/net-tcp.js
listen port: 49152
client: 127.0.0.1 65363 -> 127.0.0.1 49152
server got: ping
tjs net ok
```

## POSIX socket layer

The EwokOS public socket headers are now POSIX-shaped; txiki/libuv builds
against them directly instead of a socket header overlay:

- `struct sockaddr_in`/`sockaddr_in6`/`sockaddr_storage` put the family at
  offset 0, matching netd's internal layout.  Historic `in_addr.s_un.s_addr`
  access remains available through an anonymous union.
- `AF_UNIX`, `AF_INET6`, `sockaddr_un`, `cmsghdr`, `CMSG_*`, `SCM_RIGHTS` and
  IPv6 address types are defined.  IPv6 sockets still return `EAFNOSUPPORT`;
  Unix-domain sockets use the SDK implementation.
- `sendmsg()`/`recvmsg()` gather/scatter iovecs over the existing
  `sendto()`/`recvfrom()` paths.  Control messages are not implemented yet.
- `getsockname()`/`getpeername()` are backed by new netd commands and report
  the real local/peer endpoints.
- UDP `connect()` state, `send()`/`recv()` on connected datagram sockets,
  ephemeral port assignment at bind time, and POSIX `bind()` rebinding errors
  are implemented.
- `vfs_poll()` now measures timeouts with the fine-grained clock so libuv's
  `UV_RUN_ONCE` waits are not cut short by the scheduler tick.

## Layout

```text
Makefile                 EwokOS build rules
scripts/fetch_deps.sh    pinned dependency fetch (libuv, txiki.js)
third_party/             ignored checkouts of the pinned dependencies
patches/
  libuv-ewokos.patch     libuv platform branches
  txiki-ewokos.patch     stack size, decompression, file watching and XWin
compat/                  EwokOS <-> POSIX compatibility layer
  include/               statfs/ifaddrs/spawn overlays
  uv_ewokos_compat.h     missing POSIX declarations + errno sign fix
  uv_ewokos_glue.c       uv_exepath, uv__random_ewokos, memory/CPU/uptime
  uv_ewokos_stubs.c      libc/pthread/C++ runtime stubs
  txiki_ewokos_config.h  TJS__PLATFORM
src/mod_xwin.c           EwokOS X window/canvas binding (globalThis.tjsXwin)
src/httpclient.c         upstream lws HttpClient used by fetch()
src/httpserver.c         upstream lws HttpServer used by tjs.serve (HTTP + WS)
src/ws.c                 upstream lws WebSocket client
src/lws-evlib.c          custom lws event lib running on the libuv loop
src/lws-utils.c          lws runtime/context/vhost helpers
src/txiki_net.c          old native DNS/TCP/wolfSSL transport (fallback)
src/txiki_httpclient.c   old native HttpClient (fallback, not built)
src/txiki_ws.c           old native RFC 6455 client (fallback, not built)
src/txiki_hashing.c      tjs:hashing on wolfSSL
src/txiki_netless_stubs.c  TLS-module stub + WebCrypto surface
src/mini_tjs.c           stage-0/1 bootstrap front-end (legacy, not built)
tests/hello.js           timer + async file smoke test
tests/net-tcp.js         TCP listen/connect/accept + stream smoke test
tests/worker-main.js     Worker echo + 128 KiB payload + MessageChannel
tests/worker-child.js    Worker side of worker-main.js
tests/worker-sab.js      SharedArrayBuffer + Atomics across a Worker
tests/worker-sab-child.js  Worker side of worker-sab.js
tests/process.js         tjs.spawn + piped stdout/stderr
tests/exec.js            tjs.exec replaces the process image
tests/signal.js          uv_signal ENOSYS + SIGTERM child kill
tests/watch.js           tjs.watch ENOSYS reporting
tests/http-fetch.js      HTTP/1.1 fetch: chunked, POST, streaming upload,
                        redirects, cookies, gzip/deflate, abort
tests/compression.js     CompressionStream/DecompressionStream round trips
tests/posix-socket.js    tjs:posix-socket UDP/TCP + uv_poll
tests/hashing.js         tjs:hashing known-answer vectors
tests/serve.js           tjs.serve HTTP GET/POST/404 + WebSocket upgrade/echo
tests/snake.js           Snake game on the tjsXwin canvas + keyboard binding
tests/ws-echo.js         WebSocket text/binary echo + close handshake
tests/http-tls.js        HTTPS with allowInsecure and CA verification
tests/ws-tls.js          wss:// with CA verification
tests/host/              HTTPS/wss test servers + certificate recipe
tests/libuv/uv_test_main.c  selected upstream libuv test runner
```

## Compatibility notes

- `compat/uv_ewokos_compat.h` requires the SDK errno macros.
  Without this, libuv's `#if EDOM > 0` selects positive `UV__ERR()` values and
  a failed `uv_fs_open()` is mistaken for a valid file descriptor.
- `compat/include/spawn.h` provides no-op `posix_spawn*` entry points;
  `posix_spawn()` returns `ENOSYS`.  libuv's probe is forced off on
  `__ewokos__`, so `uv_spawn()` goes straight to `fork()`/`execve()`.
- The Ada URL parser is the only C++ code in the binary.  It is built with
  `-fno-exceptions -fno-rtti`, and `compat/uv_ewokos_stubs.c` supplies the
  small C++ runtime pieces its libstdc++ objects reference
  (`__cxa_atexit`, `__dso_handle`, `__xpg_strerror_r`, `_impure_ptr`).
- Main-thread JS stack is capped at **384 KiB**, matching the EwokOS 512 KiB
  main-thread stack.
- `uv_exepath()` parses `procinfo.cmd`, resolves a bare command through
  `$PATH`, canonicalizes relative paths, and falls back to `/bin/tjs` only
  when the kernel does not expose a command line.
- `uv__random_ewokos()` mixes the kernel fine clock, pid, addresses and an
  atomic counter through SplitMix64.  It satisfies libuv's random tests but is
  **not a CSPRNG**; TLS/WebCrypto must not use it until EwokOS exposes a real
  entropy device.
- EwokOS pthread condition variables now honor
  `pthread_condattr_setclock(CLOCK_MONOTONIC)`, and `nanosleep()` handles
  `req == rem` (libuv passes the same timespec for both).
- EwokOS `setsockopt()` accepts SO_REUSEADDR/SO_REUSEPORT and common TCP
  options as no-ops; netd does not implement their policy, but failing them
  breaks every library that sets them before bind.
- `uv_fs_copyfile()` uses the source path instead of inode identity for the
  same-file check and reopens with `O_TRUNC` because the EwokOS VFS cannot
  shrink a file through `ftruncate()`.
- `uv_fs_event` is `ENOSYS` (no inotify); `tjs.watch()` reports it.
- `uv_signal_start()` returns `ENOSYS` on `__ewokos__` instead of leaking the
  `EINVAL` from `sigaction()`; see the signal discussion above.
- libuv's child reaping uses an internal `uv_timer_t` (`loop->child_reaper`)
  polling `waitpid(WNOHANG)` every 20 ms.  `waitpid()` status is always 0.
- `uv_spawn()` creates stdio pipes with `pipe()`, not `socketpair()`;
  the process shim retains its original pipe transport.
- `vfs_poll()` re-checks shared-memory pipe readiness at least every 20 ms.
  A writer on another core can otherwise have its `PIPE_EDGE` processed by
  `piped` before the reader's `PIPE_POLL_WAIT`, losing the only wakeup; the
  bounded level-triggered re-check recovers that edge.  The same bounded
  backoff now applies to finite-timeout multi-fd polls: vfsd keeps only one
  waiter per pid, so without it libuv's poll backend can sleep until the
  deadline while an earlier fd is already readable.
- lws's wolfSSL backend uses `WOLFSSL_USER_IO` callbacks registered on the
  client/server TLS contexts.  The TLS certificate check uses
  `wolfSSL_check_ip_address()` for numeric hosts and
  `wolfSSL_check_domain_name()` otherwise, so IP-SAN certificates work.
- lws's `txiki-uv` event lib drives lws from the existing libuv loop; lws
  handles redirects, connection reuse, chunked/streamed bodies and the
  Netscape cookie jar.
- `tests/http-tls.js` and `tests/ws-tls.js` expect a TLS server on
  `10.0.2.2` (QEMU user networking) with a certificate for that IP; they are
  not self-contained like the loopback tests.  Start network tests after the
  guest network has initialized (`/bin/sleep 10` is enough).

## Remaining work

HTTP/2 interoperability, the generic TLS module and WebCrypto require
additional implementation or validation. The legacy HTTP/WebSocket sources
remain available for comparison.
