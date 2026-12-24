// tjs:posix-socket smoke test for the EwokOS txiki build.
// Covers UDP sendmsg/recvmsg, TCP listen/accept/read/write and uv_poll.
// Run with: /bin/tjs run /home/root/posix-socket.js

import { PosixSocket } from 'tjs:posix-socket';

const D = PosixSocket.defines;
const encoder = new TextEncoder();
const decoder = new TextDecoder();

function fail(message) {
    console.log('FAIL:', message);
    tjs.exit(1);
}

function randomPort() {
    return 49152 + Math.floor(Math.random() * (65535 - 49152));
}

function bindPort(sock, ip) {
    let last;
    for (let i = 0; i < 20; i++) {
        const port = randomPort();
        try {
            sock.bind(PosixSocket.createSockaddrIn(ip, port));
            return port;
        } catch (err) {
            last = err;
        }
    }
    throw last;
}

// UDP: send to ourselves and read the datagram back.
const udp = new PosixSocket(D.AF_INET, D.SOCK_DGRAM, 0);
const udpPort = bindPort(udp, '0.0.0.0');
const udpPeer = PosixSocket.createSockaddrIn('127.0.0.1', udpPort);
const payload = encoder.encode('posix-udp');
const sent = udp.sendmsg(udpPeer, undefined, 0, payload);
if (sent !== payload.length) {
    fail(`udp sendmsg returned ${sent}`);
}
const received = udp.recvmsg(payload.length, 0);
if (decoder.decode(received.data) !== 'posix-udp') {
    fail(`udp payload mismatch: ${decoder.decode(received.data)}`);
}
console.log('posix udp ok');

// TCP: PosixSocket server + tjs.connect client.
const tcp = new PosixSocket(D.AF_INET, D.SOCK_STREAM, 0);
const tcpPort = bindPort(tcp, '127.0.0.1');
tcp.listen(1);

let clientGot = '';
const client = await tjs.connect('tcp', '127.0.0.1', tcpPort);
const clientInfo = await client.opened;
const clientReader = clientInfo.readable.getReader();
const readP = (async () => {
    const { value } = await clientReader.read();
    clientGot = decoder.decode(value);
})();

await new Promise(resolve => setTimeout(resolve, 100));
const peer = tcp.accept();
if (!(peer instanceof PosixSocket)) {
    fail('accept did not return a PosixSocket');
}
const tcpPayload = encoder.encode('posix-tcp');
if (peer.write(tcpPayload) !== tcpPayload.length) {
    fail('tcp write size mismatch');
}
await readP;
if (clientGot !== 'posix-tcp') {
    fail(`tcp payload mismatch: ${clientGot}`);
}
peer.close();
tcp.close();
await client.close();
await client.closed;
console.log('posix tcp ok');

// uv_poll on a datagram socket.
const pollSock = new PosixSocket(D.AF_INET, D.SOCK_DGRAM, 0);
const pollPort = bindPort(pollSock, '127.0.0.1');
const pollPeer = PosixSocket.createSockaddrIn('127.0.0.1', pollPort);

const pollFired = new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('poll timeout')), 2000);
    pollSock.poll({
        read: () => {
            clearTimeout(timer);
            const data = pollSock.recvmsg(16, 0);
            resolve(decoder.decode(data.data));
        },
    });
});

pollSock.sendmsg(pollPeer, undefined, 0, encoder.encode('poll'));
const pollData = await pollFired;
pollSock.stopPoll();
pollSock.close();
if (pollData !== 'poll') {
    fail(`poll payload mismatch: ${pollData}`);
}
console.log('posix poll ok');
console.log('posix-socket ok');
