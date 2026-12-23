// HTTP/1.1 fetch test for the EwokOS txiki build.
//
// Starts a tiny HTTP server with tjs.listen() on loopback and drives it with
// fetch(): content-length and chunked bodies, POST, headers and a redirect.
// Run with: /bin/tjs run /home/root/http-fetch.js

const encoder = new TextEncoder();
const decoder = new TextDecoder();

function response(status, headers, body = '') {
    return responseBytes(status, headers, encoder.encode(body));
}

function responseBytes(status, headers, bytes) {
    let head = `HTTP/1.1 ${status}\r\n`;
    for (const [ name, value ] of Object.entries(headers)) {
        head += `${name}: ${value}\r\n`;
    }
    const headBytes = encoder.encode(head + '\r\n');
    const out = new Uint8Array(headBytes.length + bytes.length);
    out.set(headBytes);
    out.set(bytes, headBytes.length);
    return out;
}

async function compress(data, format) {
    const cs = new CompressionStream(format);
    const writer = cs.writable.getWriter();
    const reader = cs.readable.getReader();
    const chunks = [];
    let total = 0;
    writer.write(data);
    writer.close();
    for (;;) {
        const { value, done } = await reader.read();
        if (done) {
            break;
        }
        chunks.push(value);
        total += value.length;
    }
    const out = new Uint8Array(total);
    let off = 0;
    for (const chunk of chunks) {
        out.set(chunk, off);
        off += chunk.length;
    }
    return out;
}

async function handle(conn) {
    const info = await conn.opened;
    const reader = info.readable.getReader();
    const writer = info.writable.getWriter();

    let request = '';
    let headerEnd = -1;
    while (headerEnd === -1) {
        const { value, done } = await reader.read();
        if (done) {
            await conn.close();
            return;
        }
        request += decoder.decode(value, { stream: true });
        headerEnd = request.indexOf('\r\n\r\n');
    }

    const [ head, rest ] = request.split('\r\n\r\n');
    const lines = head.split('\r\n');
    const [ method, path ] = lines[0].split(' ');
    const headers = {};
    for (const line of lines.slice(1)) {
        const idx = line.indexOf(':');
        headers[line.slice(0, idx).toLowerCase()] = line.slice(idx + 1).trim();
    }

    let body = rest;

    if ((headers['transfer-encoding'] || '').toLowerCase().includes('chunked')) {
        /* lws sends unknown-length request bodies chunked over h1. */
        let decoded = '';

        for (;;) {
            let lineEnd = body.indexOf('\r\n');
            while (lineEnd === -1) {
                const { value, done } = await reader.read();
                if (done) {
                    break;
                }
                body += decoder.decode(value, { stream: true });
                lineEnd = body.indexOf('\r\n');
            }
            if (lineEnd === -1) {
                break;
            }
            const size = parseInt(body.slice(0, lineEnd), 16);
            body = body.slice(lineEnd + 2);
            if (!(size > 0)) {
                break;
            }
            while (body.length < size + 2) {
                const { value, done } = await reader.read();
                if (done) {
                    break;
                }
                body += decoder.decode(value, { stream: true });
            }
            decoded += body.slice(0, size);
            body = body.slice(size + 2);
        }
        body = decoded;
    } else {
        const bodyLength = Number(headers['content-length'] || 0);
        while (body.length < bodyLength) {
            const { value, done } = await reader.read();
            if (done) {
                break;
            }
            body += decoder.decode(value, { stream: true });
        }
    }

    let reply;
    if (path === '/hello') {
        reply = response(200, { 'Content-Length': 5 }, 'hello');
    } else if (path === '/chunked') {
        reply = encoder.encode(
            'HTTP/1.1 200 OK\r\n' +
            'Transfer-Encoding: chunked\r\n\r\n' +
            '5\r\nhello\r\n' +
            '6\r\n world\r\n' +
            '0\r\n\r\n');
    } else if (path === '/redirect') {
        reply = response(302, { Location: '/hello', 'Content-Length': 0 });
    } else if (path === '/set-cookie') {
        reply = response(200, {
            'Content-Length': 10,
            'Set-Cookie': 'session=abc123; Path=/',
        }, 'cookie-set');
    } else if (path === '/echo-cookie') {
        const cookie = headers.cookie || 'none';
        reply = response(200, {
            'Content-Length': encoder.encode(cookie).length,
        }, cookie);
    } else if (path === '/redirect-cookie') {
        reply = response(302, {
            Location: '/echo-cookie',
            'Content-Length': 0,
            'Set-Cookie': 'hop=1; Path=/',
        });
    } else if (path === '/gzip' || path === '/deflate' || path === '/deflate-raw') {
        const raw = encoder.encode('compressed-body '.repeat(200));
        const format = path === '/gzip' ? 'gzip'
                     : path === '/deflate' ? 'deflate' : 'deflate-raw';
        const compressed = await compress(raw, format);
        reply = responseBytes(200, {
            'Content-Length': compressed.length,
            /* A raw-deflate body is still labelled "deflate" on the wire. */
            'Content-Encoding': path === '/gzip' ? 'gzip' : 'deflate',
        }, compressed);
    } else if (path === '/large') {
        const big = 'x'.repeat(256 * 1024);
        reply = response(200, { 'Content-Length': big.length }, big);
    } else if (path === '/slow') {
        await new Promise(resolve => setTimeout(resolve, 2000));
        reply = response(200, { 'Content-Length': 4 }, 'slow');
    } else if (path === '/echo') {
        reply = response(200, {
            'Content-Length': encoder.encode(body).length,
            'X-Method': method,
        }, body);
    } else {
        reply = response(404, { 'Content-Length': 0 });
    }

    await writer.write(reply);
    await conn.close();
}

const server = await tjs.listen('tcp', '127.0.0.1', 0);
const { readable, localPort } = await server.opened;
const acceptor = readable.getReader();

(async () => {
    while (true) {
        const { value, done } = await acceptor.read();
        if (done) {
            break;
        }
        handle(value).catch(err => console.log('server error:', err.message));
    }
})();

function fail(message) {
    console.log('FAIL:', message);
    tjs.exit(1);
}

const base = `http://127.0.0.1:${localPort}`;

const r1 = await fetch(`${base}/hello`);
console.log('GET /hello:', r1.status, await r1.text());

const r2 = await fetch(`${base}/chunked`);
console.log('GET /chunked:', r2.status, await r2.text());

const r3 = await fetch(`${base}/echo`, {
    method: 'POST',
    body: 'ping-pong',
    headers: { 'X-Request-Id': 'stage5' },
});
const echo = await r3.text();
console.log('POST /echo:', r3.status, r3.headers.get('x-method'), echo);

// Streaming request body: fetch pulls chunks from a ReadableStream and the
// native client sends them once the stream closes (Content-Length upload).
const parts = [ 'stream-', 'upload-', 'body' ];
let partIndex = 0;
const upload = new ReadableStream({
    start(controller) {
        const push = () => {
            if (partIndex === parts.length) {
                controller.close();
                return;
            }
            controller.enqueue(encoder.encode(parts[partIndex++]));
            setTimeout(push, 20);
        };
        push();
    },
});
const rStream = await fetch(`${base}/echo`, { method: 'POST', body: upload, duplex: 'half' });
const streamEcho = await rStream.text();
console.log('POST /echo (stream):', rStream.status, streamEcho);
if (streamEcho !== parts.join('')) {
    fail(`streaming upload mismatch: ${streamEcho}`);
}

// Abort while a streaming upload is still open: the native worker must
// notice the abort and the fetch promise must reject with AbortError.
const abortController = new AbortController();
const stalledUpload = new ReadableStream({
    start(controller) {
        controller.enqueue(encoder.encode('partial-upload'));
    },
});
const abortedUpload = fetch(`${base}/echo`, {
    method: 'POST',
    body: stalledUpload,
    duplex: 'half',
    signal: abortController.signal,
}).then(() => 'resolved', err => err.name);
abortController.abort();
const abortedUploadResult = await abortedUpload;
console.log('stream abort result:', abortedUploadResult);
if (abortedUploadResult !== 'AbortError') {
    fail(`streaming upload abort was not AbortError: ${abortedUploadResult}`);
}

const manual = await fetch(`${base}/redirect`, { redirect: 'manual' });
console.log('GET /redirect (manual):', manual.status, manual.headers.get('location'),
            await manual.text());

let r4;
try {
    r4 = await fetch(`${base}/redirect`);
    const redirected = await r4.text();
    console.log('GET /redirect:', r4.status, r4.url, redirected);
    if (redirected !== 'hello') {
        fail(`redirect body mismatch: ${redirected}`);
    }
} catch (err) {
    console.log('redirect error:', err.message, err.stack);
    tjs.exit(1);
}

if (echo !== 'ping-pong') {
    fail(`echo mismatch: ${echo}`);
}

const concurrent = await Promise.all([
    fetch(`${base}/hello`).then(r => r.text()),
    fetch(`${base}/chunked`).then(r => r.text()),
    fetch(`${base}/hello`).then(r => r.text()),
]);
console.log('concurrent:', concurrent.join(' | '));
if (concurrent[0] !== 'hello' || concurrent[1] !== 'hello world' || concurrent[2] !== 'hello') {
    fail(`concurrent mismatch: ${concurrent.join(' | ')}`);
}

const setCookie = await fetch(`${base}/set-cookie`, { credentials: 'include' });
await setCookie.text();
const withCookie = await fetch(`${base}/echo-cookie`, { credentials: 'include' });
const cookieHeader = await withCookie.text();
console.log('cookie header:', cookieHeader);
if (!cookieHeader.includes('session=abc123')) {
    fail(`cookie jar did not send the cookie: ${cookieHeader}`);
}

const withoutCookie = await fetch(`${base}/echo-cookie`);
const noCookieHeader = await withoutCookie.text();
console.log('cookie without credentials:', noCookieHeader);
if (noCookieHeader !== 'none') {
    fail(`cookie sent without credentials: ${noCookieHeader}`);
}

const redirectedCookie = await fetch(`${base}/redirect-cookie`, { credentials: 'include' });
const redirectedCookieHeader = await redirectedCookie.text();
console.log('cookie after redirect:', redirectedCookieHeader);
if (!redirectedCookieHeader.includes('hop=1') ||
    !redirectedCookieHeader.includes('session=abc123')) {
    fail(`redirect cookie mismatch: ${redirectedCookieHeader}`);
}

const gzip = await fetch(`${base}/gzip`);
const gzipText = await gzip.text();
console.log('GET /gzip:', gzip.status, gzipText.length,
            gzip.headers.get('content-encoding'));
if (gzipText !== 'compressed-body '.repeat(200)) {
    fail('gzip body mismatch');
}

const deflate = await fetch(`${base}/deflate`);
const deflateText = await deflate.text();
console.log('GET /deflate:', deflate.status, deflateText.length);
if (deflateText !== 'compressed-body '.repeat(200)) {
    fail('deflate body mismatch');
}

const rawDeflate = await fetch(`${base}/deflate-raw`);
const rawDeflateText = await rawDeflate.text();
console.log('GET /deflate-raw:', rawDeflate.status, rawDeflateText.length);
if (rawDeflateText !== 'compressed-body '.repeat(200)) {
    fail('raw deflate body mismatch');
}

const large = await fetch(`${base}/large`);
const largeBody = await large.arrayBuffer();
console.log('GET /large:', large.status, largeBody.byteLength);
if (largeBody.byteLength !== 256 * 1024) {
    fail(`large body mismatch: ${largeBody.byteLength}`);
}

const controller = new AbortController();
const aborted = fetch(`${base}/slow`, { signal: controller.signal }).then(
    () => 'resolved',
    err => err.name);
setTimeout(() => controller.abort(), 100);
const abortResult = await aborted;
console.log('abort result:', abortResult);
if (abortResult !== 'AbortError') {
    fail(`abort did not produce AbortError: ${abortResult}`);
}

const closedPort = await fetch('http://127.0.0.1:1/').then(
    () => 'resolved',
    err => err.name);
console.log('closed port result:', closedPort);
if (closedPort !== 'TypeError') {
    fail(`closed port did not reject: ${closedPort}`);
}

await server.close();
await server.closed;
console.log('http fetch ok');
