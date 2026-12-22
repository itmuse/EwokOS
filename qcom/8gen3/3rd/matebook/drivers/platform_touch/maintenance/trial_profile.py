"""Pin the pre-filtered desktop script byte for byte except for the driver line."""
import hashlib
import pathlib
import sys

original = b"@/bin/ipcserv /drivers/matebook/touch2 /dev/touch0 --dma-identity\n"
trial = b"@/bin/ipcserv /drivers/matebook/touch4 /dev/touch0 --dma-report-test\n"
manual = sys.argv[2:] == ["manual"]
if manual:
    trial = b"@/bin/ipcserv /drivers/matebook/touch5 /dev/touch0 --dma-report-manual\n"
profile = pathlib.Path(__file__).with_name("gk_trial2.rd" if manual else "gk_trial.rd").read_bytes()
if profile.count(trial) != 1:
    sys.exit("missing or duplicate touch line")
expected = profile.replace(trial, original)
if manual:
    net = b"@/bin/ipcserv /drivers/netd              /dev/net0 /dev/wl0\n"
    services = b"@/bin/ipcserv /sbin/sessiond\n@/bin/bgrun /sbin/sshd 22\n"
    display = b"#@/bin/bgrun /bin/session -r -t /dev/tty0\n"
    if expected.count(net + services) != 1 or expected.count(display) != 1:
        sys.exit("unexpected service order")
    expected = expected.replace(net + services, net).replace(display, services + display)
digest = hashlib.sha256(expected).hexdigest()
if digest != "a6748c549c351a75921c44b8105b7d7db1449953900b9b82bd53d94e4194e946":
    sys.exit("profile differs from Gaokun3 filtered.original")
pathlib.Path(sys.argv[1]).write_text("\n".join("\"" + "".join("\\%03o" % c for c in line) + "\"" for line in profile.splitlines(True)) + "\n")
