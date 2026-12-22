include ../../../../system/make.inc
SYS_DIR = $(ewokos)/system
include $(SYS_DIR)/platform/$(ARCH)/make.rule

BUILD_DIR = $(SYS_DIR)/build_$(ARCH)/$(HW)
TARGET = ../../build/drivers/matebook/platform_touch
CFLAGS += -I. -Ihimax -I$(BUILD_DIR)/include
SRCS = main.c lab_guard.c frame_queue.c himax_touch.c himax/himax_protocol.c himax/hx_algo.c \
       q8b_spi.c q8b_dma.c q8b_platform.c q8b_smmu.c himax_gpio.c himax_fifo.c himax_native_transport.c
OBJS = $(addprefix $(ARCH)/,$(SRCS:.c=.o))

all: $(TARGET)

$(TARGET): $(OBJS) $(BUILD_DIR)/lib/libewoksys.a
	@mkdir -p $(dir $@)
	$(LD) -Ttext=100 $(OBJS) -o $@ -L$(BUILD_DIR)/lib $(EWOK_LIBC)

test:
	sh tests/run.sh

clean:
	rm -f $(CONSUMER_OBJS) $(CONSUMER_OBJS:.o=.d) $(CONSUMER)
	rm -f $(LIVE_OBJS) $(OFFLINE_OBJS) $(LIVE_OBJS:.o=.d) $(OFFLINE_OBJS:.o=.d) $(LAB) $(LAB)_exclusive
	rm -f $(OBJS) $(OBJS:.o=.d) $(TARGET)

.PHONY: all clean test

-include $(OBJS:.o=.d)

# Diagnostics are opt-in build targets only. Never link the offline
# instrumented engine or SMMU writers into the live utility.
LAB = ../../build/drivers/matebook/touch_dma_lab
LAB_COMMON = touch_dma_lab.c lab_live.c lab_guard.c q8b_smmu.c
CONSUMER = ../../build/drivers/matebook/touch_consumer
CONSUMER_OBJS = $(addprefix $(ARCH)/lab-exclusive/,touch_consumer.o touch_channel.o frame_queue.o)
LAB_EXCLUSIVE = $(LAB_COMMON) lab_sampler.c touch_channel.c himax/hx_algo.c himax_gpio.c himax_fifo.c lab_spi.c q8b_spi.c himax/himax_protocol.c
LIVE_OBJS = $(addprefix $(ARCH)/lab/,$(LAB_COMMON:.c=.o))
OFFLINE_OBJS = $(addprefix $(ARCH)/lab-exclusive/,$(LAB_EXCLUSIVE:.c=.o))

.PHONY: lab lab-exclusive lab-consumer
lab: $(LAB)
lab-exclusive: $(LAB)_exclusive
lab-consumer: $(CONSUMER)

$(ARCH)/lab/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DQ8B_LAB -Werror=implicit-function-declaration -c $< -o $@

$(ARCH)/lab-exclusive/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DQ8B_LAB -DQ8B_LAB_OFFLINE -Werror=implicit-function-declaration -c $< -o $@

$(LAB): $(LIVE_OBJS) $(BUILD_DIR)/lib/libewoksys.a
	@mkdir -p $(@D)
	$(LD) -Ttext=100 $(LIVE_OBJS) -o $@ -L$(BUILD_DIR)/lib $(EWOK_LIBC)

$(LAB)_exclusive: $(OFFLINE_OBJS) $(BUILD_DIR)/lib/libewoksys.a
	@mkdir -p $(@D)
	$(LD) -Ttext=100 $(OFFLINE_OBJS) -o $@ -L$(BUILD_DIR)/lib $(EWOK_LIBC)

$(CONSUMER): $(CONSUMER_OBJS) $(BUILD_DIR)/lib/libewoksys.a
	@mkdir -p $(@D)
	$(LD) -Ttext=100 $(CONSUMER_OBJS) -o $@ -L$(BUILD_DIR)/lib $(EWOK_LIBC)

-include $(CONSUMER_OBJS:.o=.d) $(LIVE_OBJS:.o=.d) $(OFFLINE_OBJS:.o=.d)
