// Worker + MessageChannel smoke test for the EwokOS txiki build.
// Run with: /bin/tjs run /home/root/worker-main.js
//
// The worker thread is backed by uv_thread_create() (1 MiB EwokOS stack) and
// message delivery goes through uv_async; the JS stack limit is 384 KiB in
// both the main thread and the worker.

const worker = new Worker('/home/root/worker-child.js');

const timer = setTimeout(() => {
    console.log('worker timeout');
    worker.terminate();
    tjs.exit(1);
}, 5000);

let step = 0;

worker.onmessage = event => {
    if (step === 0) {
        step = 1;
        console.log('worker reply:', event.data);
        setTimeout(() => worker.postMessage('ping2'), 10);
        return;
    }

    if (step === 1) {
        step = 2;
        console.log('worker reply:', event.data);

        // 128 KiB round trip exercises the structured-clone path.
        setTimeout(() => worker.postMessage({
            op: 'echo',
            data: 'x'.repeat(128 * 1024),
        }), 10);
        return;
    }

    if (step === 2 && event.data.op === 'echo-ok') {
        console.log('worker large payload:', event.data.length);
        clearTimeout(timer);
        worker.terminate();
        channelTest();
    }
};

worker.onmessageerror = event => {
    console.log('worker messageerror:', event);
};

worker.onerror = event => {
    console.log('worker error:', event.message);
    clearTimeout(timer);
    tjs.exit(1);
};

worker.postMessage('ping');

function channelTest() {
    const { port1, port2 } = new MessageChannel();
    const channelTimer = setTimeout(() => {
        console.log('channel timeout');
        tjs.exit(1);
    }, 3000);

    port2.onmessage = event => {
        port2.postMessage(`pong:${event.data}`);
    };

    port1.onmessage = event => {
        clearTimeout(channelTimer);
        console.log('channel reply:', event.data);
        port1.close();
        port2.close();
        console.log('worker ok');
        tjs.exit(0);
    };

    port1.postMessage('ping');
}
