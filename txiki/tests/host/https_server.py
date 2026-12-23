#!/usr/bin/env python3
"""Tiny HTTPS server for tests/http-tls.js.

Listens on 0.0.0.0:18443 by default.  QEMU user networking exposes the host
loopback as 10.0.2.2, and the test certificate must cover that IP.
"""
import http.server
import os
import ssl
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18443
CERT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(BASE, 'server.pem')
KEY = sys.argv[3] if len(sys.argv) > 3 else os.path.join(BASE, 'server.key')


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def do_GET(self):
        body = b'hello-tls'
        self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Content-Type', 'text/plain')
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def log_message(self, fmt, *args):
        print('https', self.address_string(), fmt % args, flush=True)


httpd = http.server.HTTPServer(('0.0.0.0', PORT), Handler)
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain(CERT, KEY)
httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
print('https listening', PORT, flush=True)
httpd.serve_forever()
