// HTTP and WebSocket server test for the EwokOS txiki build.
//
// Starts tjs.serve() on loopback, then exercises it with fetch() and the
// global WebSocket client.  Run with: /bin/tjs run /home/root/serve.js

const server = tjs.serve({
    port: 0,
    listenIp: '127.0.0.1',
    async fetch(req, ctx) {
        const url = new URL(req.url);

        if (url.pathname === '/ws') {
            if (!ctx.server.upgrade(req)) {
                return new Response('upgrade failed', { status: 400 });
            }
            return;
        }
        if (url.pathname === '/hello') {
            return new Response('hello-server', { headers: { 'x-served-by': 'tjs' } });
        }
        if (url.pathname === '/echo') {
            return new Response(`${req.method}:${await req.text()}`);
        }
        return new Response('not found', { status: 404 });
    },
    websocket: {
        message(ws, msg) {
            if (typeof msg === 'string') {
                ws.sendText(`echo:${msg}`);
            } else {
                ws.sendBinary(msg);
            }
        },
    },
});

const base = `http://127.0.0.1:${server.port}`;

const hello = await fetch(`${base}/hello`);
const helloBody = await hello.text();
console.log('GET /hello:', hello.status, hello.headers.get('x-served-by'), helloBody);
if (helloBody !== 'hello-server') {
    console.log('FAIL: unexpected GET body');
    tjs.exit(1);
}

const echo = await fetch(`${base}/echo`, { method: 'POST', body: 'serve-ping' });
const echoBody = await echo.text();
console.log('POST /echo:', echo.status, echoBody);
if (echoBody !== 'POST:serve-ping') {
    console.log('FAIL: unexpected POST body');
    tjs.exit(1);
}

const missing = await fetch(`${base}/missing`);
console.log('GET /missing:', missing.status);
if (missing.status !== 404) {
    console.log('FAIL: unexpected 404 status');
    tjs.exit(1);
}

const ws = new WebSocket(`ws://127.0.0.1:${server.port}/ws`);
const opened = new Promise((resolve, reject) => {
    ws.onopen = resolve;
    ws.onerror = e => reject(new Error(e.message || 'websocket error'));
});
await opened;

ws.send('serve-ping');
const echoed = await new Promise(resolve => {
    ws.onmessage = e => resolve(e.data);
});
console.log('ws echo:', echoed);
if (echoed !== 'echo:serve-ping') {
    console.log('FAIL: unexpected WebSocket echo');
    tjs.exit(1);
}

const closed = new Promise(resolve => { ws.onclose = resolve; });
ws.close(1000, 'done');
await closed;

await server.close();
console.log('serve ok');
