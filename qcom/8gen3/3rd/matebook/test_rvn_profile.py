"""Host-only checks of the persistent and early RVN boot profiles."""
import tempfile
import unittest
from pathlib import Path

import rvn_profile as rvn


class Profile(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.ramfs = self.root / "ramfs"
        for base in (self.root, self.ramfs):
            (base / "etc").mkdir(parents=True)
            (base / "drivers/8gen3").mkdir(parents=True)
        helper = self.root / rvn.HELPER
        helper.parent.mkdir()
        helper.write_bytes(b"helper")
        helper.chmod(0o755)
        self.owner = self.root / "drivers/matebook/gaokun-usb"
        self.owner.write_bytes(b"".join(("/etc/" + key).encode() for key in rvn.MARKERS))
        for base in (self.root, self.ramfs):
            (base / "drivers/8gen3/usbhostd").write_bytes(self.owner.read_bytes())
        self.init = self.root / "etc/init.rd"
        self.init.write_text(rvn.KEYBOARD + "\n")
        rvn.stage(self.root, True)

    def test_enabled(self):
        rvn.verify(self.root, self.ramfs)
        self.assertEqual(self.init.read_text().splitlines(), [rvn.BOOT, rvn.KEYBOARD])
        for path in rvn.marker_files(self.ramfs):
            self.assertEqual(path.read_bytes(), rvn.MARKERS[path.name])
        self.assertFalse((self.ramfs / rvn.HELPER).exists())

    def test_partial(self):
        for path in rvn.marker_files(self.root):
            path.unlink()
            with self.assertRaises(SystemExit):
                rvn.verify(self.root, self.ramfs)
            path.write_bytes(b"wrong")
            with self.assertRaises(SystemExit):
                rvn.verify(self.root, self.ramfs)
            path.write_bytes(rvn.MARKERS[path.name])

    def test_order_and_owner(self):
        (self.ramfs / "drivers/8gen3/usbhostd").write_bytes(b"other")
        with self.assertRaises(SystemExit):
            rvn.verify(self.root, self.ramfs)
        for lines in ([rvn.KEYBOARD, rvn.BOOT], [rvn.BOOT, rvn.BOOT, rvn.KEYBOARD],
                      ["@/bin/ipcserv /drivers/8gen3/usbhostd", rvn.BOOT, rvn.KEYBOARD]):
            self.init.write_text("\n".join(lines))
            with self.assertRaises(SystemExit):
                rvn.verify(self.root)

    def test_firmware_rebuild(self):
        self.init.write_text(rvn.KEYBOARD + "\n")
        rvn.stage(self.root, False)
        self.assertFalse((self.root / rvn.HELPER).exists())
        self.assertFalse(any(path.exists() for path in rvn.marker_files(self.root)))
        with self.assertRaises(SystemExit):
            rvn.verify(self.root)
        self.owner.write_bytes(b"firmware")
        (self.root / "drivers/8gen3/usbhostd").write_bytes(b"firmware")
        rvn.verify(self.root, self.ramfs)
        self.assertFalse(any(path.exists() for path in rvn.marker_files(self.ramfs)))


if __name__ == "__main__":
    unittest.main()
