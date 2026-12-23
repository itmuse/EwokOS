include ../../../../system/make.inc
SYS_DIR = $(ewokos)/system
include $(SYS_DIR)/platform/$(ARCH)/make.rule

BUILD_DIR = $(SYS_DIR)/build_$(ARCH)/$(HW)
BSP = ../../../../system/libs/bsp
TARGET = ../../build/drivers/matebook/gaokun-usb
OBJS = $(ARCH)/usbhostd.o $(ARCH)/bsp_usb.o $(ARCH)/msc.o
CFLAGS += -I. -I$(BSP)/include -I$(BUILD_DIR)/include \
          -I$(SYS_DIR)/gui/libs/usb/include -I$(SYS_DIR)/gui/libs/hid/include

.PHONY: all clean test
all: $(TARGET)

$(ARCH)/usbhostd.o: $(SYS_DIR)/gui/drivers/usbhostd/usbhostd.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

$(ARCH)/bsp_usb.o: $(BSP)/src/bsp_usb.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DGAOKUN3_USB_MSC -c $< -o $@

$(TARGET): $(OBJS) $(addprefix $(BUILD_DIR)/lib/,libbsp.a libhid.a libusb.a libewoksys.a)
	$(LD) -Ttext=100 $(OBJS) -o $@ -L$(BUILD_DIR)/lib $(BSP_LFLAGS) -lusb -lhid $(EWOK_LIBC)

test:
	sh tests/run.sh

clean:
	rm -f $(OBJS) $(OBJS:.o=.d) $(TARGET)

-include $(OBJS:.o=.d)
