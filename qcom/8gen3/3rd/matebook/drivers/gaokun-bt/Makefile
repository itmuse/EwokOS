include ../../../../system/make.inc
SYS_DIR = $(ewokos)/system
include $(SYS_DIR)/platform/$(ARCH)/make.rule
TARGET = ../../build/drivers/matebook/gaokun-bt
BTD_DIR = $(SYS_DIR)/gui/drivers/btd
CFLAGS += -I$(SDK_DIR)/include -I$(SYS_DIR)/gui/libs/bt/include -I$(SYS_DIR)/gui/libs/hid/include
SRCS = geni_uart.c qca_uart_protocol.c uart_transport.c btd.c btd_known.c btd_classic.c btd_l2cap.c btd_hid.c btd_le.c btd_p256.c
OBJS = $(addprefix $(ARCH)/,$(SRCS:.c=.o))
vpath %.c $(BTD_DIR)
$(ARCH)/btd.o: CFLAGS += -DGK_BT_INIT_BACKOFF=1

.PHONY: all clean test
all: $(TARGET)
$(TARGET): $(OBJS) $(SDK_DIR)/lib/libbsp.a $(SDK_DIR)/lib/libhid.a $(SDK_DIR)/lib/libewoksys.a
	$(LD) -Ttext=100 $(OBJS) -o $@ -L$(SDK_DIR)/lib -lbsp -lhid $(EWOK_LIBC)
$(ARCH)/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@
clean:
	rm -f $(OBJS) $(OBJS:.o=.d) $(TARGET)
-include $(OBJS:.o=.d)

HOSTCC ?= cc
test:
	@set -e; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	$(HOSTCC) -std=c99 -Wall -Wextra -Werror test_transport.c qca_uart_protocol.c -o "$$tmp/transport"; \
	"$$tmp/transport"; \
	$(HOSTCC) -std=c99 -Wall -Wextra -Werror test_protocol.c qca_uart_protocol.c -o "$$tmp/protocol"; \
	cd ../../../../firmware/qca && "$$tmp/protocol"
