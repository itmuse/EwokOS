include ../../../../system/make.inc
SYS_DIR = $(ewokos)/system
include $(SYS_DIR)/platform/$(ARCH)/make.rule
BOARD = ../../../..
BSP = $(BOARD)/system/libs/bsp
DRIVERS = $(BOARD)/system/drivers
OUT = ../../build/drivers/matebook
WLAN = $(OUT)/gaokun-wlan
PCIED = $(OUT)/gaokun-pcied
CFLAGS += -DPLATFORM_GAOKUN3=1 -DWOLFSSL_USER_SETTINGS -I$(BSP)/include -I$(BOARD)/include -I$(SDK_DIR)/include
vpath %.c $(DRIVERS)/wlan $(DRIVERS)/pcied $(BSP)/src
WLAN_SRCS = wlan.c wcn_mhi.c wcn_qmi.c wcn_board.c wcn_ce.c wcn_htc.c wcn_wmi.c \
	wcn_htt.c wcn_dp.c wcn_sta.c wcn_wpa.c wcn_net.c wcn_util.c wcn_config.c
WLAN_OBJS = $(addprefix $(ARCH)/,$(WLAN_SRCS:.c=.o)) $(ARCH)/pcie.o
PCIE_OBJS = $(ARCH)/pcied.o $(ARCH)/pcie.o
OBJS = $(sort $(WLAN_OBJS) $(PCIE_OBJS))
LIBS = $(SDK_DIR)/lib/libbsp.a $(SDK_DIR)/lib/libewoksys.a

.PHONY: all clean test
all: $(WLAN) $(PCIED)
$(WLAN): $(WLAN_OBJS) $(LIBS) $(SDK_DIR)/lib/libtinyjson.a $(SDK_DIR)/lib/libwolfssl.a
	$(LD) -Ttext=100 $(WLAN_OBJS) -o $@ -L$(SDK_DIR)/lib -ltinyjson -lwolfssl -lbsp $(EWOK_LIBC)
$(PCIED): $(PCIE_OBJS) $(LIBS)
	$(LD) -Ttext=100 $(PCIE_OBJS) -o $@ -L$(SDK_DIR)/lib -lbsp $(EWOK_LIBC)
$(ARCH)/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -f $(OBJS) $(OBJS:.o=.d) $(WLAN) $(PCIED)
-include $(OBJS:.o=.d)

HOSTCC ?= cc
test:
	@set -e; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	for gk in 0 1; do \
		$(HOSTCC) -std=c99 -Wall -Wextra -Werror -I$(BSP)/include -I$(DRIVERS)/wlan \
			-DPLATFORM_GAOKUN3=$$gk test_profile.c -o "$$tmp/profile"; \
		"$$tmp/profile"; \
	done
