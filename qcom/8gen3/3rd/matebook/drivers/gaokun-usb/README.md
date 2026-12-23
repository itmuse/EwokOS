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
