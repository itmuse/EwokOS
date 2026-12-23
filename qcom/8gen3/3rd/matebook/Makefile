# Build against the 8gen3 SDK. Only the explicit overlay target selects
# the Gaokun3 services for the persistent root and the boot RAMFS.
BOARD_DRIVERS = platform_touch rtc powerd gaokun-usb gaokun-bt gaokun-wlan
DRIVERS = $(BOARD_DRIVERS) himaxd

.PHONY: all $(DRIVERS) test clean overlay profile
all: $(DRIVERS) audio

include audio.mk

$(DRIVERS):
	$(MAKE) -C drivers/$@

test:
	@set -e; for driver in $(filter-out gaokun-usb,$(DRIVERS)); do $(MAKE) -C drivers/$$driver test; done

clean:
	@set -e; for driver in $(DRIVERS); do $(MAKE) -C drivers/$$driver clean; done
	rm -rf build build-host

# Keep the existing desktop, ordering and IPC service arguments. xtouch
# applies the source driver's 180-degree mapping once, after frame decoding.
profile:
	mkdir -p build/etc/x
	cp etc/x/xtouch-himax.json build/etc/x/
	sed -e '/^#/d' -e '/^$$/d' \
	    -e 's|/drivers/8gen3/wlan |/drivers/matebook/gaokun-wlan |' \
	    -e 's|/drivers/8gen3/btd |/drivers/matebook/gaokun-bt |' \
	    -e 's|/drivers/8gen3/powerd |/drivers/matebook/powerd |' \
	    -e 's|/drivers/timed$$|/drivers/matebook/rtc /dev/time|' \
	    -e 's|/drivers/8gen3/hid_touchd .*|/drivers/matebook/platform_touch /dev/touch0|' \
	    -e 's|/sbin/x/xtouch  */dev/touch0|/sbin/x/xtouch -c /etc/x/xtouch-himax.json /dev/touch0|' \
	    ../../system/etc/xwin/init.rd > build/etc/init.rd
	@set -e; for driver in gaokun-wlan gaokun-bt powerd rtc platform_touch; do \
		test "$$(grep -c "^@/bin/ipcserv /drivers/matebook/$$driver " build/etc/init.rd)" = 1; \
	done
	@test "$$(grep -c "^@/bin/ipcserv /drivers/8gen3/pcied " build/etc/init.rd)" = 1
	@grep -q 'xtouch -c /etc/x/xtouch-himax.json /dev/touch0' build/etc/init.rd
	@! grep -E '/drivers/(timed|8gen3/(powerd|hid_touchd|btd|wlan|usbhostd))([[:space:]]|$$)' build/etc/init.rd

overlay: $(BOARD_DRIVERS) audio firmware profile
	cp build/drivers/matebook/gaokun-usb build/drivers/8gen3/usbhostd
	# init filters the canonical pcied path when the RAMFS already owns PCIe.
	cp build/drivers/matebook/gaokun-pcied build/drivers/8gen3/pcied

# Host-only RVN tests exercise the USB producer, keyb0 reader and
# simulated controllers. No tablet, firmware package or cross SDK needed.
EWOK_ROOT := $(if $(ewokos),$(abspath $(ewokos)),$(abspath ../../../../..))
.PHONY: test-keyboard
test: test-keyboard
test-keyboard:
	sh "$(EWOK_ROOT)/system/gui/drivers/usbhostd/tests/run.sh"
	sh "$(EWOK_ROOT)/system/gui/drivers/usbhostd/tests/run-rvn-reader.sh"
	$(MAKE) -C drivers/gaokun-usb test ewokos="$(EWOK_ROOT)"
