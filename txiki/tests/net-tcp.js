// TCP listen/connect/accept smoke test for the EwokOS txiki build.
// Run with: /bin/tjs run /home/root/net-tcp.js

const server = await tjs.listen('tcp', '127.0.0.1', 0);
const { readable, localPort } = await server.opened;

console.log('listen port:', localPort);

const acceptP = readable.getReader().read();
const client = await tjs.connect('tcp', '127.0.0.1', localPort);
const clientInfo = await client.opened;

console.log('client:', clientInfo.localAddress, clientInfo.localPort,
            '->', clientInfo.remoteAddress, clientInfo.remotePort);

const writer = clientInfo.writable.getWriter();
await writer.write(new TextEncoder().encode('ping'));

const accepted = (await acceptP).value;
const serverInfo = await accepted.opened;
const reader = serverInfo.readable.getReader();
const { value } = await reader.read();

console.log('server got:', new TextDecoder().decode(value));

await client.close();
await accepted.close();
await server.close();
await client.closed;
await accepted.closed;
await server.closed;

console.log('tjs net ok');
