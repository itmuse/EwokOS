// Worker side of tests/worker-main.js.

addEventListener('message', event => {
    if (typeof event.data === 'string') {
        postMessage(`pong:${event.data}`);
        return;
    }

    if (event.data && event.data.op === 'echo') {
        postMessage({ op: 'echo-ok', length: event.data.data.length });
    }
});
