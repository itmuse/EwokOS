// tjs.exec() replaces the tjs process image with the target program; on
// success it never returns.  Run with: /bin/tjs run /home/root/exec.js

tjs.exec(['/bin/echo', 'hello-exec']);

// Unreachable unless exec fails.
console.log('tjs.exec returned');
