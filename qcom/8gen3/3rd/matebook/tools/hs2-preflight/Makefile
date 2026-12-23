include ../../../../system/make.inc
include $(ewokos)/system/platform/$(ARCH)/make.rule

TARGET = ../../build/drivers/matebook/hs2-boot
HOST = ../../build-host
.PHONY: all test clean FORCE
all: $(TARGET)

$(TARGET): boot.c init.c preflight.c ../../../../system/libs/bsp/include/bsp/hs2_resources.h FORCE
	@mkdir -p $(ARCH)
	$(CC) $(CFLAGS) -I$(SDK_DIR)/include -I../../../../include -Werror=implicit-function-declaration -Os -c $< -o $(ARCH)/boot.o
	$(LD) -Ttext=100 $(ARCH)/boot.o -o $@ -L$(SDK_DIR)/lib $(EWOK_LIBC)

test:
	@mkdir -p $(HOST)
	clang -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined test.c -o $(HOST)/preflight-test
	$(HOST)/preflight-test
	clang -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined test-init.c -o $(HOST)/init-test
	$(HOST)/init-test

clean:
	rm -f $(ARCH)/boot.o $(ARCH)/boot.d $(TARGET)

-include $(ARCH)/boot.d
