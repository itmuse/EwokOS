// CompressionStream/DecompressionStream test for the EwokOS txiki build.
// Exercises the miniz-backed gzip, deflate and deflate-raw formats.
// Run with: /bin/tjs run /home/root/compression.js

const encoder = new TextEncoder();
const decoder = new TextDecoder();
const text = 'Hello, World! '.repeat(100);

async function collect(stream) {
    const reader = stream.getReader();
    const chunks = [];
    let total = 0;
    for (;;) {
        const { value, done } = await reader.read();
        if (done) {
            break;
        }
        chunks.push(value);
        total += value.length;
    }
    const out = new Uint8Array(total);
    let off = 0;
    for (const chunk of chunks) {
        out.set(chunk, off);
        off += chunk.length;
    }
    return out;
}

async function roundtrip(format) {
    const input = encoder.encode(text);

    const cs = new CompressionStream(format);
    const writer = cs.writable.getWriter();
    const compressedP = collect(cs.readable);

    await writer.write(input);
    await writer.close();
    const compressed = await compressedP;

    const ds = new DecompressionStream(format);
    const dwriter = ds.writable.getWriter();
    const decompressedP = collect(ds.readable);

    await dwriter.write(compressed);
    await dwriter.close();
    const decompressed = await decompressedP;

    const output = decoder.decode(decompressed);
    console.log(`${format}: ${input.length} -> ${compressed.length} -> ${decompressed.length}`);

    if (output !== text) {
        console.log(`FAIL: ${format} roundtrip mismatch`);
        tjs.exit(1);
    }
    return compressed;
}

const gzip = await roundtrip('gzip');
if (gzip[0] !== 0x1f || gzip[1] !== 0x8b) {
    console.log('FAIL: gzip magic missing');
    tjs.exit(1);
}
await roundtrip('deflate');
await roundtrip('deflate-raw');

console.log('compression ok');
