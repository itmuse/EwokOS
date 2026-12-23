"""Keep the Gaokun3 switchroot handoff and early USB profile in sync."""
from pathlib import Path
import shutil
import sys

ETC = Path(__file__).resolve().parent / "etc"
MARKERS = {
    "gaokun3-usb": b"gaokun3-usb-mp-v1\n",
    "gaokun3-hs2-reset": b"gaokun3-hs2-reset-v1\n",
    "gaokun3-qmp": b"gaokun3-qmp-v1\n",
}
HELPER = "drivers/matebook/hs2-boot"
BOOT = "@/" + HELPER + " --boot"
KEYBOARD = "@/bin/ipcserv /drivers/8gen3/hid_keybd /dev/keyb0 /dev/usb0"


def require(ok, what):
    if not ok:
        raise SystemExit("Gaokun3 USB profile: " + what)


def marker_files(root):
    return [root / "etc" / name for name in MARKERS]


def stage(root, enabled):
    """Called only on a freshly generated persistent init.rd."""
    init = root / "etc/init.rd"
    lines = init.read_text().splitlines()
    keys = [i for i, line in enumerate(lines) if " ".join(line.split()) == KEYBOARD]
    require(len(keys) == 1, "expected one USB keyboard reader")
    require(not any(HELPER in line for line in lines), "duplicate HS2 startup")
    legacy = root / "etc/gaokun3-hs2"
    if legacy.exists():
        legacy.unlink()
    if enabled:
        for path in marker_files(root):
            require((ETC / path.name).read_bytes() == MARKERS[path.name], path.name)
            shutil.copyfile(ETC / path.name, path)
        lines.insert(keys[0], BOOT)
        init.write_text("\n".join(lines) + "\n")
    else:
        # A firmware-only rebuild must not inherit a previous QMP overlay.
        for path in marker_files(root) + [root / HELPER]:
            if path.exists():
                path.unlink()


def verify(root, ramfs=None):
    init = root / "etc/init.rd"
    lines = init.read_text().splitlines() if init.is_file() else []
    helper = root / HELPER
    markers = marker_files(root)
    board_usb = root / "drivers/matebook/gaokun-usb"
    if not any(p.exists() for p in markers + [helper]) and not any(HELPER in line for line in lines):
        if board_usb.is_file():
            require(b"/etc/gaokun3-hs2-reset" not in board_usb.read_bytes(),
                    "HS2 driver requires all three boot markers")
        return
    require(not (root / "etc/gaokun3-hs2").exists(), "conflicting legacy HS2 mode")
    require(helper.is_file() and helper.stat().st_mode & 0o111, "missing executable hs2-boot")
    commands = [" ".join(line.split()) for line in lines if line.startswith("@")]
    require([c for c in commands if HELPER in c] == [BOOT]
            and commands.count(KEYBOARD) == 1
            and commands.index(BOOT) + 1 == commands.index(KEYBOARD), "invalid HS2 startup order")
    require(not any("/usbhostd" in c or "/gaokun-usb" in c for c in commands),
            "persistent root must reuse the early USB owner")
    owner = (root / "drivers/8gen3/usbhostd").read_bytes()
    require(board_usb.is_file() and owner == board_usb.read_bytes(),
            "persistent usbhostd differs from the board driver")
    for path in markers:
        require(path.is_file() and path.read_bytes() == MARKERS[path.name], path.name)
        require(("/etc/" + path.name).encode() in owner, "USB owner lacks " + path.name)
    if ramfs is not None:
        require((ramfs / "drivers/8gen3/usbhostd").read_bytes() == owner, "early USB owner mismatch")
        for path in markers:
            shutil.copyfile(path, ramfs / "etc" / path.name)


if __name__ == "__main__":
    action, directory, *options = sys.argv[1:]
    if action == "stage":
        require(options in (["0", "0"], ["1", "1"]), "HS2 and QMP must be enabled or disabled together")
        stage(Path(directory), options[0] == "1")
    elif action == "verify":
        verify(Path(directory))
    elif action == "ramfs":
        verify(Path(directory), Path(options[0]))
    else:
        raise SystemExit("unknown USB profile action")
