# Gaokun3 USB host

This optional replacement for EwokOS usbhostd uses the Gaokun3
`vendor/drivers/gaokun-usb/msc.c` bulk-only SCSI transport and its 64-page
read cache. It supports a single disk with 512-byte logical sectors and
READ CAPACITY(10). The board BSP selects the new transport only when
building this binary with GAOKUN3_USB_MSC.

The native usbhostd owns enumeration, hubs, HID subscriptions, QCA USB
Bluetooth, the USBMSC_CMD_* interface and block requests. It serializes
access with its USB lock. The SC8280XP BSP provides xHCI DMA, DWC3 handoff
and IRQ-assisted event draining. This replaces the source platform's
polled usb_main, generated IDL and block_class_service dependencies.

Build with make after building the 8gen3 SDK including libbsp, libadreno,
libusb and libhid. Run make test for an in-memory BOT device regression.
The output is ../../build/drivers/matebook/gaokun-usb. Packaging this
binary does not enable it. It must replace the regular usbhostd in a
test boot profile, keeping its arguments (including --no-msc-mount for
rootfs probing). Never run both daemons or restart the controller while
a USB filesystem is mounted. Hardware behavior is unverified.

For a test image the EFI makefile takes drivers/8gen3/usbhostd from
qcom/8gen3/system/build_aarch64. Stage the replacement at that path before
rebuilding the initramfs. Changing only the persistent root does not
replace the early controller owner retained across switchroot.

## RVN-KB12 internal USB keyboard

Adapted from the Gaokun3 hardwares branch claude/gk-rvn-qmp at b663eaac.
The MateBook target builds its own xHCI, DWC3 and BSP USB objects.
Only the six-port internal controller's direct full-speed device on root
port 3 gets the eight-byte EP0 prefix, descriptor recovery and deferred
retry policy. The USB-C controllers and external hubs keep their normal
enumeration path. Building this driver directly defaults to firmware-managed PHYs.
Port snapshots use the existing USB lock and leave change bits pending.

The separate experimental build options GK_RVN_HS2=1 and, additionally,
GK_RVN_QMP=1 compile hardware bring-up paths. HS2 can change suspend
and clock settings on a matched board. The one-shot HS2 reset and QMP
initialization retain the source runtime gates. No experiment markers
are installed by this target. The explicit MateBook overlay selects HS2
and QMP together. Set both to 0 for firmware-only operation. With QMP,
GK_RVN_PHYC8 defaults to 1 to reproduce the deployed HS2 sequence
(default X0 0x63, board override 0x67 after X3). Set GK_RVN_PHYC8=0
to omit the override. PHYC8 requires HS2. A successful host simulation cannot establish that the internal
controller clock advances or the keyboard enumerates on a real tablet.

The host-only test target includes simulated controllers, descriptor
errors, hotplug, delay handling, PHY guards, QMP and MSC regression tests.
