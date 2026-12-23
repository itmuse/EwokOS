# Board overlay only. Keep the shared 8gen3 rootfs and firmware unchanged.
.PHONY: audio firmware
audio:
	$(MAKE) -C ../../system/bin/adspas TARGET_DIR="$(CURDIR)/build"
	$(MAKE) -C ../../system/bin/npupas TARGET_DIR="$(CURDIR)/build"
	$(MAKE) -C ../../system/drivers/soundd TARGET_DIR="$(CURDIR)/build"

HOSTCC ?= cc
SOUND = ../../system/drivers/soundd
CHECK = drivers/gaokun-snd
firmware:
	@test -n "$(GAOKUN3_SRC)" || { echo 'Set GAOKUN3_SRC to platform/Gaokun3' >&2; exit 1; }
	cd "$(GAOKUN3_SRC)" && shasum -a 256 -c "$(CURDIR)/$(CHECK)/firmware.sha256"
	mkdir -p build-host
	$(HOSTCC) -std=c11 -Wall -Wextra -Werror -I$(SOUND) -I../../include \
		$(CHECK)/check.c $(CHECK)/firmware.c $(SOUND)/protocol.c -o build-host/check-adsp
	build-host/check-adsp "$(GAOKUN3_SRC)/system/firmware/adsp/qcadsp8280.mbn"
	sh $(CHECK)/stage.sh "$(GAOKUN3_SRC)"
