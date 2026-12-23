include ../make.inc
SYS_DIR = $(ewokos)/system

BUILD_DIR = $(SYS_DIR)/build_$(ARCH)/$(HW)
TARGET_DIR = $(BUILD_DIR)/rootfs

# Same site-packages ride-along as projects/vLLM: the pure-Python sglang
# package installs under /lib/python3.12/site-packages.  There is NO C
# module of its own -- sglang consumes the vLLM subset's model executor,
# loaders, tokenizer and sampler (import vllm...), which ride on _torch
# and _vllm in lib-dynload.  Dependency direction follows ownership:
# SGLang -> vLLM -> PyTorch -> Python; projects/Makefile orders SGLang
# after vLLM.  The server is launched as a module (EwokOS execs only
# ELF, so there is no /bin/sh script wrapper):
#   python3 -m sglang.launch_server --model-path PATH --port 30000
PY_SITE = $(TARGET_DIR)/lib/python3.12/site-packages

all: libs install-py

# The vllm package (and its _torch/_vllm extensions) must be installed
# first; auto-build it when absent so a bare `make SGLang` works
# (PyTorch/vLLM Makefile idiom).
libs:
	@if [ ! -d $(PY_SITE)/vllm ]; then \
		$(MAKE) -C ../vLLM ARCH=$(ARCH) HW=$(HW); \
	fi

install-py: libs
	mkdir -p $(PY_SITE)/sglang/srt/mem_cache $(PY_SITE)/sglang/srt/managers \
		$(PY_SITE)/sglang/srt/entrypoints $(PY_SITE)/sglang/examples
	cp sglang/*.py $(PY_SITE)/sglang/
	cp sglang/srt/*.py $(PY_SITE)/sglang/srt/
	cp sglang/srt/mem_cache/*.py $(PY_SITE)/sglang/srt/mem_cache/
	cp sglang/srt/managers/*.py $(PY_SITE)/sglang/srt/managers/
	cp sglang/srt/entrypoints/*.py $(PY_SITE)/sglang/srt/entrypoints/
	cp examples/*.py $(PY_SITE)/sglang/examples/

clean:
	rm -rf $(PY_SITE)/sglang

.PHONY: all libs install-py clean