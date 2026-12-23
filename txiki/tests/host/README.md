# Host-side TLS fixtures for the EwokOS txiki tests

`tests/http-tls.js` and `tests/ws-tls.js` expect TLS servers on the QEMU
user-net host address `10.0.2.2`, with a certificate whose SAN covers that IP.
Generate a throwaway CA and server certificate in this directory:

```sh
openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
    -keyout ca.key -out ca.pem -subj "/CN=EwokOS Test CA"
openssl req -newkey rsa:2048 -nodes \
    -keyout server.key -out server.csr -subj "/CN=10.0.2.2"
printf "subjectAltName=IP:10.0.2.2,DNS:localhost\n" > ext.cnf
openssl x509 -req -in server.csr -CA ca.pem -CAkey ca.key -CAcreateserial \
    -out server.pem -days 365 -extfile ext.cnf
```

Start the servers on the host:

```sh
python3 tests/host/https_server.py 18443
python3 tests/host/wss_server.py 18444
```

Copy `ca.pem` into the guest as `/home/root/test-ca.pem` (or install it in the
rootfs) and run:

```text
/bin/tjs --tls-ca /home/root/test-ca.pem run /home/root/http-tls.js
/bin/tjs --tls-ca /home/root/test-ca.pem run /home/root/ws-tls.js
```

The tests use `--tls-ca` instead of the embedded Mozilla bundle because the CA
is local.  Without `--tls-ca` the verified HTTPS request would fail with
`certificate verify failed`, which is the expected result for a private CA.
