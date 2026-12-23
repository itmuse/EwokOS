// Signal support on EwokOS.
// Run with: /bin/tjs run /home/root/signal.js
//
// The kernel routes only SYS_SIG_STOP/SYS_SIG_KILL through one process-wide
// entry point, so libuv's uv_signal (POSIX sigaction + self-pipe) is not
// available and reports ENOSYS.  Terminating a child through
// uv_process_kill(pid, SIGTERM) does work because EwokOS maps SIGTERM to
// SYS_SIG_KILL.

try {
    tjs.addSignalListener('SIGINT', () => {
        console.log('signal handled');
    });
    console.log('signal listener unexpectedly installed');
    tjs.exit(1);
} catch (err) {
    console.log('addSignalListener:', err.message);
}

const sleep = tjs.spawn(['/bin/sleep', '30'], {
    stdout: 'ignore',
    stderr: 'ignore',
});

sleep.kill('SIGTERM');
const status = await sleep.wait();

console.log('killed status:', status.exit_status, status.term_signal);
console.log('signal ok');
