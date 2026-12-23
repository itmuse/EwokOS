include ../../../../system/make.inc
SYS_DIR = $(ewokos)/system
include $(SYS_DIR)/platform/$(ARCH)/make.rule

BUILD_DIR = $(SYS_DIR)/build_$(ARCH)/$(HW)
BSP = ../../../../system/libs/bsp
TARGET = ../../build/drivers/matebook/gaokun-usb
# Build controller and device code with the same headers. Never reuse an
# experimental object when switching back to the firmware-only profile.
PROFILE = firmware
CFLAGS += -DGK_RVN_KB12 -DGK_RVN_MP7
ifeq ($(GK_RVN_HS2),1)
PROFILE = hs2
CFLAGS += -DGK_RVN_HS2
ifeq ($(GK_RVN_QMP),1)
PROFILE = qmp
CFLAGS += -DGK_RVN_QMP
endif
else ifeq ($(GK_RVN_QMP),1)
$(error GK_RVN_QMP requires GK_RVN_HS2=1)
endif
# The deployed QMP image applies the Gaokun3 PHYC selector-0 override.
# This also changes dwc3_hs2_reset_t, so use a separate object directory.
GK_RVN_PHYC8 ?= $(GK_RVN_QMP)
ifeq ($(GK_RVN_PHYC8),1)
ifneq ($(GK_RVN_HS2),1)
$(error GK_RVN_PHYC8 requires GK_RVN_HS2=1)
endif
PROFILE := $(PROFILE)-phyc8
CFLAGS += -DGK_RVN_PHYC8=1
endif
OBJDIR = $(ARCH)/$(PROFILE)
OBJS = $(addprefix $(OBJDIR)/,usbhostd.o bsp_usb.o msc.o xhci.o dwc3.o)
CFLAGS += -I. -I$(BSP)/include -I$(BSP)/../../../include -I$(BUILD_DIR)/include \
          -I$(SYS_DIR)/gui/libs/usb/include -I$(SYS_DIR)/gui/libs/hid/include

.PHONY: all clean test
all: $(TARGET)

$(OBJDIR)/usbhostd.o: $(SYS_DIR)/gui/drivers/usbhostd/usbhostd.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/bsp_usb.o: $(BSP)/src/bsp_usb.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DGAOKUN3_USB_MSC -c $< -o $@

$(OBJDIR)/msc.o: msc.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/%.o: $(BSP)/src/%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

# The output name is shared across profiles, so relink even if switching
# back to older cached objects.
.PHONY: force-link
$(TARGET): force-link $(OBJS) $(addprefix $(BUILD_DIR)/lib/,libbsp.a libhid.a libusb.a libewoksys.a)
	$(LD) -Ttext=100 $(OBJS) -o $@ -L$(BUILD_DIR)/lib $(BSP_LFLAGS) -lusb -lhid $(EWOK_LIBC)

test:
	ewokos="$(abspath $(ewokos))" sh tests/run.sh
	ewokos="$(abspath $(ewokos))" sh $(BSP)/tests/run-typec.sh
	ewokos="$(abspath $(ewokos))" sh $(BSP)/tests/run-qmp.sh

clean:
	rm -f $(ARCH)/*/*.o $(ARCH)/*/*.d $(TARGET)

-include $(OBJS:.o=.d)
