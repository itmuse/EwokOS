// Worker SharedArrayBuffer/Atomics test for the EwokOS txiki build.
// Run with: /bin/tjs run /home/root/worker-sab.js
//
// The worker receives a SharedArrayBuffer through structured clone and writes
// to it with Atomics; the main thread observes the writes directly.

const worker = new Worker('/home/root/worker-sab-child.js');
const sab = new SharedArrayBuffer(16);
const view = new Int32Array(sab);
const timer = setTimeout(() => {
    console.log('sab timeout');
    worker.terminate();
    tjs.exit(1);
}, 5000);

worker.onmessage = event => {
    clearTimeout(timer);
    const value = Atomics.load(view, 0);
    const added = Atomics.load(view, 1);
    console.log('sab reply:', event.data, 'value:', value, 'added:', added);
    worker.terminate();
    if (value !== 42 || added !== 7) {
        tjs.exit(1);
    }
    console.log('worker sab ok');
    tjs.exit(0);
};

worker.postMessage({ sab });
