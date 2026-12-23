// Child-process smoke test for the EwokOS txiki build.
// Run with: /bin/tjs run /home/root/process.js
//
// EwokOS waitpid() does not preserve the child's exit code, so exit_status
// is always 0 and term_signal is always null; only lifecycle completion is
// observable.

const proc = tjs.spawn(['/bin/echo', 'hello-spawn'], {
    stdout: 'pipe',
    stderr: 'pipe',
});

const [status, stdout, stderr] = await Promise.all([
    proc.wait(),
    proc.stdout.text(),
    proc.stderr.text(),
]);

console.log('spawn pid:', proc.pid);
console.log('spawn status:', status.exit_status, status.term_signal);
console.log('spawn stdout:', JSON.stringify(stdout));
console.log('spawn stderr:', JSON.stringify(stderr));

if (!stdout.includes('hello-spawn')) {
    console.log('spawn failed: missing child output');
    tjs.exit(1);
}

try {
    tjs.spawn(['/no/such/binary'], { stdout: 'ignore', stderr: 'ignore' });
    console.log('missing binary unexpectedly spawned');
    tjs.exit(1);
} catch (err) {
    console.log('spawn error:', err.message);
}

console.log('process ok');
