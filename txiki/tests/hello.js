console.log('hello from tjs on EwokOS');
console.log('version:', tjs.version);
console.log('cwd:', tjs.cwd);

setTimeout(async () => {
    console.log('timer fired');
    await tjs.writeFile('/tmp/tjs-out.txt', 'stage-1 upstream ok');
    const data = await tjs.readFile('/tmp/tjs-out.txt');
    console.log('read back:', new TextDecoder().decode(data));
}, 50);
