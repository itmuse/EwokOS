#!/usr/bin/env python3
"""Tiny TLS WebSocket echo server for tests/ws-tls.js.

Listens on 0.0.0.0:18444 by default; the certificate must cover 10.0.2.2
(the QEMU user-net host loopback).
"""
import base64
import hashlib
import os
import socket
import ssl
import struct
import sys
import threading

BASE = os.path.dirname(os.path.abspath(__file__))
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18444
CERT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(BASE, 'server.pem')
KEY = sys.argv[3] if len(sys.argv) > 3 else os.path.join(BASE, 'server.key')
GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'


def recv_exact(conn, n):
    buf = b''
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError('eof')
        buf += chunk
    return buf


def frame(opcode, payload):
    head = bytes([0x80 | opcode])
    n = len(payload)
    if n < 126:
        head += bytes([n])
    elif n <= 0xffff:
        head += bytes([126]) + struct.pack('!H', n)
    else:
        head += bytes([127]) + struct.pack('!Q', n)
    return head + payload


def handle(conn):
    data = b''
    while b'\r\n\r\n' not in data:
        chunk = conn.recv(4096)
        if not chunk:
            conn.close()
            return
        data += chunk

    head, rest = data.split(b'\r\n\r\n', 1)
    lines = head.decode('latin-1').split('\r\n')
    key = ''
    for line in lines[1:]:
        if line.lower().startswith('sec-websocket-key:'):
            key = line.split(':', 1)[1].strip()
    accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
    conn.sendall((
        'HTTP/1.1 101 Switching Protocols\r\n'
        'Upgrade: websocket\r\n'
        'Connection: Upgrade\r\n'
        f'Sec-WebSocket-Accept: {accept}\r\n\r\n'
    ).encode())

    buf = rest
    while True:
        while len(buf) < 2:
            buf += conn.recv(4096)
        opcode = buf[0] & 0x0f
        masked = (buf[1] & 0x80) != 0
        n = buf[1] & 0x7f
        off = 2
        if n == 126:
            while len(buf) < 4:
                buf += conn.recv(4096)
            n = struct.unpack('!H', buf[2:4])[0]
            off = 4
        elif n == 127:
            while len(buf) < 10:
                buf += conn.recv(4096)
            n = struct.unpack('!Q', buf[2:10])[0]
            off = 10
        mask = b''
        if masked:
            while len(buf) < off + 4:
                buf += conn.recv(4096)
            mask = buf[off:off + 4]
            off += 4
        while len(buf) < off + n:
            buf += conn.recv(4096)
        payload = bytearray(buf[off:off + n])
        buf = buf[off + n:]
        if masked:
            for i in range(len(payload)):
                payload[i] ^= mask[i & 3]
        payload = bytes(payload)

        if opcode == 0x8:
            conn.sendall(frame(0x8, payload[:2]))
            conn.close()
            return
        if opcode == 0x9:
            conn.sendall(frame(0xA, payload))
            continue
        if opcode in (0x1, 0x2):
            conn.sendall(frame(opcode, payload))
            print('wss echo', opcode, len(payload), flush=True)


srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(('0.0.0.0', PORT))
srv.listen(8)
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain(CERT, KEY)
print('wss listening', PORT, flush=True)

while True:
    conn, addr = srv.accept()
    try:
        conn = ctx.wrap_socket(conn, server_side=True)
    except Exception as exc:
        print('wss handshake failed', exc, flush=True)
        continue
    threading.Thread(target=handle, args=(conn,), daemon=True).start()
