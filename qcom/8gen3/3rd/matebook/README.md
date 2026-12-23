# MateBook E Go (Gaokun3) drivers

The source snapshot is `drivers/platform/Gaokun3/vendor/drivers`. Its GN
services share SC8280XP code with RadxaQ8B. This port uses EwokOS IPC,
VFS and the existing 8gen3 BSP. Only the explicit board overlay selects
these services in the X desktop profile.

| Source | EwokOS owner and scope |
| --- | --- |
| gaokun-input | Existing platform_touch, HX83121A SPI FIFO and frame queue. xtouch maps raw (x,y) to (2559−x,1599−y) on the 2560×1600 landscape display. No second touch owner. |
| gaokun-power | Existing Huawei EC powerd and PMK8350 rtc. The Gaokun3 loader reads RTCInfo as a fallback for unset SDAM. This fallback does not persist the offset automatically. |
| gaokun-usb | Native usbhostd with the Gaokun3 MSC transport and cache. The existing xHCI and HID stack handles other devices. |
| gaokun-bt | Native btd with QUP0 SE2 UART, WCN6855 patch and NVM setup. |
| gaokun-wlan and shared PCIe | Board builds of pcied and wlan select the common WCN6855 firmware even for subsystem 17cb:0108. The source gaokun-pcie directory is empty. |
| gaokun-snd | Existing soundd and kernel PAS backend with board ADSP firmware. See drivers/gaokun-snd for firmware validation and cDSP staging. |

## Build and verify

Run from the EwokOS repository root with the AArch64 bare-metal toolchain,
host C compiler, shasum, Python 3, e2fsprogs and e2tools on PATH.
Set GAOKUN3_SRC to the unpacked board directory. The firmware binaries
remain local. No step writes a physical device.

```sh
hw=hardwares/qcom/8gen3
board=$hw/3rd/matebook
export GAOKUN3_SRC=/path/to/drivers/platform/Gaokun3
make -C "$hw/kernel" ewokos="$PWD" all
make -C "$hw/system" x_sys
make -C "$board" test
make -C "$board" overlay
sh "$hw/test/run-usb-bt-setup.sh"
sh "$hw/test/run-wlan-boot-progress.sh"
```

The overlay in `build/` is a partial tree. For a test build, merge it into
a fresh copy of the X rootfs before packaging the RAMFS. Keep the same
merged tree for the persistent filesystem. The example uses x_sys above,
before the system final target moves its files.

```sh
root=$(mktemp -d)
cp -Rp system/build_aarch64/8gen3/rootfs/. "$root/"
cp -Rp "$board/build/." "$root/"
make -C "$hw/efi" GAOKUN3=1 SYSTEM_ROOT="$root" all
e2fsck -fn "$hw/efi/initramfs.img"
debugfs -R 'cat /drivers/8gen3/usbhostd' "$hw/efi/initramfs.img" | cmp - "$root/drivers/matebook/gaokun-usb"
debugfs -R 'cat /drivers/8gen3/pcied' "$hw/efi/initramfs.img" | cmp - "$root/drivers/matebook/gaokun-pcied"
```

The RAMFS starts the USB and PCIe owners at their standard paths.
Keeping the pcied path lets init filter its second invocation after
switchroot. The shared board profile and rootfs policy are unchanged.
The EFI target regenerates local boot artifacts in the 8gen3 efi directory.
Rebuild them with the matching system tree before using another board.

Host checks cover the protocols and firmware layout. Hardware startup,
touch alignment, radio connectivity, audio output and NPU execution still
need device validation. The overlay leaves the existing soundd LPASS
hardware gate in place and does not create /etc/snd.lpass. It does not
include the external QAIRT runtime.

## Magnetic keyboard (Huawei RVN-KB12)

The board overlay includes the keyboard in the early USB host. The
persistent profile already connects hid_keybd to /dev/usb0 and the X
input client to /dev/keyb0. No second USB owner is needed.

The HID implementation follows the gk-rvn-qmp worktree (f001803a5 plus
its later MI_02 changes). The cover exposes 12d1:10b8, MI_00 mouse and
MI_02 keyboard/pointing input on interrupt endpoint 0x81. The driver
keeps Report protocol for the shared touchpad and accepts eight-byte
keyboard frames. Detaching the keyboard releases held keys. Temporary
raw report logging is excluded.

Run `make -C hardwares/qcom/8gen3/3rd/matebook test-keyboard` from the
repository root for the offline HID, reader, controller and storage tests.
The reader test mocks USB and VFS boundaries. On hardware, check for an
advancing HC0 MFINDEX, root port 3 enumeration, MI_02 with kbd=1, actual
typing, and release after detach.

The explicit MateBook `overlay` target enables HS2 and QMP together.
It puts `gaokun3-usb`, `gaokun3-hs2-reset` and `gaokun3-qmp` in `/etc`.
The Gaokun3 EFI build checks the board driver and markers and copies the
three files to the normal boot RAMFS. After switchroot the persistent
`init.rd` runs `@/drivers/matebook/hs2-boot --boot` synchronously once,
immediately before the USB keyboard reader. It checks the board, resource
layout and idle controller before asking the running USB owner to reset HS2.

To disable both paths, run `make -C "$board" overlay GK_RVN_HS2=0`.
This removes the helper and gate files from the overlay. Always merge into
a fresh rootfs and rebuild the RAMFS to avoid stale files in previously
copied trees. A standalone driver build keeps the firmware-only default.

On Gaokun3 the historical usbhostd (SHA256 prefix `e2f29917`) and
hs2-boot (`5847879d`) produced `abc` and `Shift+A` after a manual
invocation. Cold boot with the automatic handoff, touchpad operation and
the rebuilt IPC/MSC stack still need hardware verification.
