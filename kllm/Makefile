# projects/kllm - ported q4o inference engine (renamed kllm) on KUDA.
#
# Builds libkllm.a (host-side engine + CUDA-derived device kernels compiled
# offline into kllm_ops.cubin) and the kllm CLI.
#
#   make ARCH=aarch64 HW=orin.nano
#   make host              # macOS/Linux CPU-reference binary for verification

PROJS_ROOT_DIR = ..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)
OBJDIR = $(ARCH)/$(HW)

# The engine host code is C++17 with exceptions (EwokOS's EWOK_STL provides
# the missing <stdexcept>/<chrono>/<thread>/<condition_variable>/<filesystem>
# and cxx_runtime provides the minimal exception ABI shims).
CXXFLAGS += -Iinclude -I$(PROJS_ROOT_DIR)/kuda/include \
            -std=c++17 -fexceptions -fno-threadsafe-statics -DEWOKOS_BUILD=1
ifeq ($(HW),e300)
CXXFLAGS += -march=armv8.2-a+dotprod -DKLLM_MUSA=1
endif
LDFLAGS += -L $(BUILD_DIR)/lib

ifeq ($(HW),e300)
KLLM_CPU_ONLY ?= 1
else
KLLM_CPU_ONLY ?= 0
endif

ifeq ($(KLLM_CPU_ONLY),1)
SRCS = $(wildcard src/*.cpp) src/backend/cpu_backend.cpp
OBJS = $(patsubst src/%.cpp,$(OBJDIR)/src/%.o,$(SRCS))
CPU_STUB_OBJ = $(OBJDIR)/scripts/host_kuda_stub.o
else
SRCS = $(wildcard src/*.cpp) src/backend/cpu_backend.cpp src/backend/kuda_backend.cpp
OBJS = $(patsubst src/%.cpp,$(OBJDIR)/src/%.o,$(SRCS))
endif
KLLM_LIB = $(BUILD_DIR)/lib/libkllm.a

TASK = kllm
TASK_OBJ = $(OBJDIR)/tools/kllm_cli.o
TASK_DIR = $(BUILD_DIR)/rootfs/bin
KUDA_LIB = $(BUILD_DIR)/lib/libkuda.a
CUBIN_SRC = kllm_ops.cubin
CUBIN_OUT = $(BUILD_DIR)/rootfs/models/kllm_ops.cubin

ifeq ($(HW),orin.nano)
GPU_LIBS = -lkudabsp -lga10br -lbsp
else ifeq ($(HW),strix.halo)
GPU_LIBS = -lkudabsp -lbsp
else ifeq ($(HW),e300)
GPU_LIBS = -lbsp -lz
else ifeq ($(KLLM_CPU_ONLY),1)
GPU_LIBS =
else
GPU_LIBS = -lkudabsp
endif

SUPPORTED_HW := orin.nano strix.halo e300
ifeq ($(filter $(HW),$(SUPPORTED_HW)),)
all:
	@echo "kllm: skipped for HW=$(HW) (supported: $(SUPPORTED_HW))"
else
all: $(TASK)
endif

$(OBJDIR)/src/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJDIR)/tools/%.o: tools/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -I$(BUILD_DIR)/include -c $< -o $@

$(OBJDIR)/scripts/host_kuda_stub.o: scripts/host_kuda_stub.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(KLLM_LIB): $(OBJS) $(if $(CPU_STUB_OBJ),$(CPU_STUB_OBJ))
	@mkdir -p $(dir $@)
	rm -f $@
	$(AR) rcs $@ $(OBJS) $(CPU_STUB_OBJ)

ifeq ($(KLLM_CPU_ONLY),1)
$(TASK): $(TASK_OBJ) $(KLLM_LIB) $(SDK_DIR)/lib/libewoksys.a
	mkdir -p $(TASK_DIR)
	$(LD) -z norelro -Ttext=100 $(TASK_OBJ) --start-group $(GPU_LIBS) $(KLLM_LIB) --end-group -o $(TASK_DIR)/$(TASK) $(LDFLAGS) -lsocket -lopenlibm $(EWOK_LIBC) -lewokstl -lcxx
else
$(TASK): $(TASK_OBJ) $(KLLM_LIB) $(KUDA_LIB) $(SDK_DIR)/lib/libewoksys.a
	mkdir -p $(TASK_DIR) $(dir $(CUBIN_OUT))
	cp -f $(CUBIN_SRC) $(CUBIN_OUT)
	$(LD) -z norelro -Ttext=100 $(TASK_OBJ) -u kuda_backend_bsp --start-group $(GPU_LIBS) $(KUDA_LIB) $(KLLM_LIB) --end-group -o $(TASK_DIR)/$(TASK) $(LDFLAGS) -lsocket -lopenlibm $(EWOK_LIBC) -lewokstl -lcxx
endif

# Device cubins: compiled offline with nvcc (sm_87) via scripts/build_cubins.sh.
cubin:
	sh scripts/build_cubins.sh

# Host CPU-reference build for functional verification off-device.
HOST_CXX ?= c++
host:
	mkdir -p host
	$(HOST_CXX) -std=c++17 -O2 -pthread -Iinclude -o host/kllm tools/kllm_cli.cpp \
		src/*.cpp src/backend/cpu_backend.cpp scripts/host_kuda_stub.cpp

clean:
	rm -rf $(ALL_ARCH_DIRS) host
	rm -f $(KLLM_LIB)

.PHONY: all cubin host clean
