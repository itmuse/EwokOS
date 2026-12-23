// Worker side of worker-sab.js: write to shared memory with Atomics.

onmessage = event => {
    const view = new Int32Array(event.data.sab);
    Atomics.store(view, 0, 42);
    Atomics.add(view, 1, 7);
    postMessage('written');
};
