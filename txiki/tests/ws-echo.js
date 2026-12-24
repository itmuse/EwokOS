// WebSocket echo test for the EwokOS txiki build.
//
// A tiny RFC 6455 echo server runs on loopback (SHA-1 is implemented in JS so
// the test needs no crypto module); the global WebSocket client connects,
// exchanges text and binary messages, then performs a clean close.
// Run with: /bin/tjs run /home/root/ws-echo.js

const WS_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11';
const encoder = new TextEncoder();
const decoder = new TextDecoder();

function sha1(bytes) {
    const h = new Uint32Array([ 0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0 ]);
    const ml = bytes.length * 8;
    const withPad = new Uint8Array(((bytes.length + 8) >> 6) * 64 + 64);
    withPad.set(bytes);
    withPad[bytes.length] = 0x80;
    const view = new DataView(withPad.buffer);
    view.setUint32(withPad.length - 4, ml >>> 0, false);
    view.setUint32(withPad.length - 8, Math.floor(ml / 0x100000000), false);

    const rol = (n, s) => (n << s) | (n >>> (32 - s));
    for (let off = 0; off < withPad.length; off += 64) {
        const w = new Uint32Array(80);
        for (let i = 0; i < 16; i++) {
            w[i] = view.getUint32(off + i * 4, false);
        }
        for (let i = 16; i < 80; i++) {
            w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        }
        let [ a, b, c, d, e ] = h;
        for (let i = 0; i < 80; i++) {
            let f, k;
            if (i < 20) {
                f = (b & c) | (~b & d);
                k = 0x5A827999;
            } else if (i < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1;
            } else if (i < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDC;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6;
            }
            const t = (rol(a, 5) + f + e + k + w[i]) >>> 0;
            e = d;
            d = c;
            c = rol(b, 30) >>> 0;
            b = a;
            a = t;
        }
        h[0] = (h[0] + a) >>> 0;
        h[1] = (h[1] + b) >>> 0;
        h[2] = (h[2] + c) >>> 0;
        h[3] = (h[3] + d) >>> 0;
        h[4] = (h[4] + e) >>> 0;
    }

    const out = new Uint8Array(20);
    const outView = new DataView(out.buffer);
    for (let i = 0; i < 5; i++) {
        outView.setUint32(i * 4, h[i], false);
    }
    return out;
}

function base64(bytes) {
    const table = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
    let out = '';
    for (let i = 0; i < bytes.length; i += 3) {
        const a = bytes[i];
        const b = i + 1 < bytes.length ? bytes[i + 1] : 0;
        const c = i + 2 < bytes.length ? bytes[i + 2] : 0;
        out += table[a >> 2];
        out += table[((a & 3) << 4) | (b >> 4)];
        out += i + 1 < bytes.length ? table[((b & 15) << 2) | (c >> 6)] : '=';
        out += i + 2 < bytes.length ? table[c & 63] : '=';
    }
    return out;
}

function concat(a, b) {
    const out = new Uint8Array(a.length + b.length);
    out.set(a);
    out.set(b, a.length);
    return out;
}

function frame(opcode, payload) {
    let head;
    if (payload.length < 126) {
        head = new Uint8Array([ 0x80 | opcode, payload.length ]);
    } else if (payload.length <= 0xffff) {
        head = new Uint8Array([ 0x80 | opcode, 126, payload.length >> 8, payload.length & 0xff ]);
    } else {
        head = new Uint8Array(10);
        head[0] = 0x80 | opcode;
        head[1] = 127;
        let len = payload.length;
        for (let i = 9; i >= 2; i--) {
            head[i] = len & 0xff;
            len = Math.floor(len / 256);
        }
    }
    return concat(head, payload);
}

async function serve(conn) {
    const info = await conn.opened;
    const reader = info.readable.getReader();
    const writer = info.writable.getWriter();

    let buf = new Uint8Array(0);
    const push = chunk => {
        buf = concat(buf, chunk);
    };
    const take = n => {
        const out = buf.slice(0, n);
        buf = buf.slice(n);
        return out;
    };

    // Handshake.
    while (decoder.decode(buf).indexOf('\r\n\r\n') === -1) {
        const { value, done } = await reader.read();
        if (done) {
            await conn.close();
            return;
        }
        push(value);
    }

    const text = decoder.decode(buf);
    const headEnd = text.indexOf('\r\n\r\n') + 4;
    const head = text.slice(0, headEnd);
    take(headEnd);
    console.log('ws server: handshake');

    const keyLine = head.split('\r\n').find(l => l.toLowerCase().startsWith('sec-websocket-key:'));
    const key = keyLine.split(':')[1].trim();
    const protocolLine = head.split('\r\n').find(l => l.toLowerCase().startsWith('sec-websocket-protocol:'));
    const customLine = head.split('\r\n').find(l => l.toLowerCase().startsWith('x-test:'));
    if (!customLine || customLine.split(':')[1].trim() !== 'yes') {
        await conn.close();
        return;
    }
    const accept = base64(sha1(encoder.encode(key + WS_GUID)));
    const protocol = protocolLine ? protocolLine.split(':')[1].trim().split(',')[0].trim() : '';
    let reply = 'HTTP/1.1 101 Switching Protocols\r\n' +
        'Upgrade: websocket\r\n' +
        'Connection: Upgrade\r\n' +
        `Sec-WebSocket-Accept: ${accept}\r\n`;
    if (protocol) {
        reply += `Sec-WebSocket-Protocol: ${protocol}\r\n`;
    }
    await writer.write(encoder.encode(reply + '\r\n'));

    // Frames.
    for (;;) {
        while (buf.length < 2) {
            const { value, done } = await reader.read();
            if (done) {
                await conn.close();
                return;
            }
            push(value);
        }

        let len = buf[1] & 0x7f;
        let off = 2;
        if (len === 126) {
            while (buf.length < 4) {
                push((await reader.read()).value);
            }
            len = (buf[2] << 8) | buf[3];
            off = 4;
        } else if (len === 127) {
            while (buf.length < 10) {
                push((await reader.read()).value);
            }
            len = 0;
            for (let i = 2; i < 10; i++) {
                len = len * 256 + buf[i];
            }
            off = 10;
        }
        const masked = (buf[1] & 0x80) !== 0;
        const maskLen = masked ? 4 : 0;
        while (buf.length < off + maskLen + len) {
            push((await reader.read()).value);
        }

        const opcode = buf[0] & 0x0f;
        const mask = buf.slice(off, off + maskLen);
        off += maskLen;
        const payload = take(off + len).slice(off);
        if (masked) {
            for (let i = 0; i < payload.length; i++) {
                payload[i] ^= mask[i & 3];
            }
        }

        if (opcode === 0x8) {
            await writer.write(frame(0x8, payload.slice(0, 2)));
            await conn.close();
            return;
        }
        if (opcode === 0x9) {
            await writer.write(frame(0xA, payload));
            continue;
        }
        if (opcode === 0x1 || opcode === 0x2) {
            await writer.write(frame(opcode, payload));
        }
    }
}

const server = await tjs.listen('tcp', '127.0.0.1', 0);
const { readable, localPort } = await server.opened;
const acceptor = readable.getReader();

(async () => {
    for (;;) {
        const { value, done } = await acceptor.read();
        if (done) {
            break;
        }
        serve(value).catch(err => console.log('ws server error:', err.message));
    }
})();

function fail(message) {
    console.log('FAIL:', message);
    tjs.exit(1);
}

const ws = new WebSocket(`ws://127.0.0.1:${localPort}/echo`, {
    protocols: [ 'chat' ],
    headers: { 'X-Test': 'yes' },
});
ws.binaryType = 'arraybuffer';
const messages = [];

const opened = new Promise((resolve, reject) => {
    ws.onopen = () => resolve();
    ws.onerror = e => reject(new Error(e.message || 'websocket error'));
});

await opened;
console.log('ws open, protocol:', ws.protocol);
if (ws.protocol !== 'chat') {
    fail('subprotocol not negotiated');
}

ws.send('hello ws');
ws.send(new Uint8Array([ 1, 2, 3, 4 ]).buffer);

const closed = new Promise(resolve => {
    ws.onclose = event => resolve({ code: event.code, reason: event.reason });
});

ws.addEventListener('message', e => {
    if (typeof e.data === 'string') {
        messages.push(e.data);
        console.log('ws text:', e.data);
        if (messages.length === 1) {
            // binary message is still pending
        } else {
            ws.close(1000, 'done');
        }
    } else {
        const bytes = new Uint8Array(e.data);
        console.log('ws binary:', bytes.join(','));
        if (bytes.join(',') !== '1,2,3,4') {
            fail('binary payload mismatch');
        }
        ws.close(1000, 'done');
    }
});

const closeInfo = await closed;
console.log('ws close:', closeInfo.code, JSON.stringify(closeInfo.reason));

if (messages[0] !== 'hello ws') {
    fail(`text payload mismatch: ${messages[0]}`);
}

await server.close();
await server.closed;
console.log('websocket ok');
