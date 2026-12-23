// wss:// echo test for the EwokOS txiki build.
//
// Expects a TLS WebSocket echo server on 10.0.2.2:18444.  Run tjs with:
//   /bin/tjs --tls-ca /home/root/test-ca.pem run /home/root/ws-tls.js

const ws = new WebSocket('wss://10.0.2.2:18444/echo');
ws.binaryType = 'arraybuffer';

const opened = new Promise((resolve, reject) => {
    ws.onopen = () => resolve();
    ws.onerror = e => reject(new Error(e.message || 'websocket error'));
});

await opened;
console.log('wss open');

const messages = [];
const both = new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('wss timeout')), 5000);
    ws.addEventListener('message', event => {
        if (typeof event.data === 'string') {
            messages.push(event.data);
        } else {
            messages.push(new Uint8Array(event.data).join(','));
        }
        if (messages.length === 3) {
            clearTimeout(timer);
            resolve();
        }
    });
});

ws.send('hello wss');
ws.send('second');
ws.send(new Uint8Array([ 9, 8, 7 ]).buffer);

await both;
console.log('wss messages:', messages.join(' | '));

if (messages[0] !== 'hello wss' || messages[1] !== 'second' || messages[2] !== '9,8,7') {
    console.log('FAIL: unexpected echo');
    tjs.exit(1);
}

const closed = new Promise(resolve => {
    ws.onclose = event => resolve(event.code);
});
ws.close(1000, 'done');
console.log('wss close:', await closed);
console.log('wss ok');
