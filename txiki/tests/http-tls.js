// HTTPS fetch test for the EwokOS txiki build.
//
// Expects a TLS server on 10.0.2.2:18443 (QEMU user-net host loopback) with a
// certificate for IP 10.0.2.2.  Run tjs with:
//   /bin/tjs --tls-ca /home/root/test-ca.pem run /home/root/http-tls.js
//
// The first request skips verification (allowInsecure); the second one must
// validate the server certificate against the CA bundle.

const insecure = await fetch('https://10.0.2.2:18443/hello', { allowInsecure: true });
console.log('tls insecure:', insecure.status, await insecure.text());

const verified = await fetch('https://10.0.2.2:18443/hello');
const body = await verified.text();
console.log('tls verified:', verified.status, body);

if (body !== 'hello-tls') {
    console.log('FAIL: unexpected body');
    tjs.exit(1);
}

console.log('https ok');
