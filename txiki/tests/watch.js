// File watching is not implemented on EwokOS: libuv uses no-fsevents.c, so
// uv_fs_event_init() returns ENOSYS and tjs.watch must surface that error.
// Run with: /bin/tjs run /home/root/watch.js

try {
    tjs.watch('/tmp', () => {});
    console.log('watch unexpectedly succeeded');
    tjs.exit(1);
} catch (err) {
    console.log('watch error:', err.message);
    console.log('watch ok');
}
