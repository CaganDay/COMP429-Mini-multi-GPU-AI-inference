NVCC     ?= nvcc
ARCH     ?= native
CXXFLAGS ?= -O3 -std=c++17
INCLUDES  = -Iinclude
LDFLAGS  ?= -lcublas -lnccl -Xcompiler -pthread

BUILD_DIR = build

HEADERS = \
	include/cuda_utils.cuh \
	include/kernels.cuh \
	include/kernels.h \
	include/sampling.h \
	include/gpt2.cuh \
	include/tp_runtime.cuh

KERNEL_SRCS = \
	src/kernels/embedding.cu \
	src/kernels/layernorm.cu \
	src/kernels/gelu.cu \
	src/kernels/softmax.cu \
	src/kernels/sampling.cu \
	src/kernels/ops.cu

MODEL_SRCS = \
	src/gpt2.cu

.PHONY: all gpt2 run test_kernels test_sampling test_nccl test_sharding run_tests clean

all: gpt2

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/gpt2: $(KERNEL_SRCS) $(MODEL_SRCS) src/main.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(CXXFLAGS) -arch=$(ARCH) $(INCLUDES) \
		$(KERNEL_SRCS) $(MODEL_SRCS) src/main.cu \
		$(LDFLAGS) -o $@

gpt2: $(BUILD_DIR)/gpt2

run: gpt2
	./$(BUILD_DIR)/gpt2

$(BUILD_DIR)/test_kernels: $(KERNEL_SRCS) tests/test_kernels.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(CXXFLAGS) -arch=$(ARCH) $(INCLUDES) \
		$(KERNEL_SRCS) tests/test_kernels.cu \
		-o $@

$(BUILD_DIR)/test_sampling: $(KERNEL_SRCS) tests/test_sampling.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(CXXFLAGS) -arch=$(ARCH) $(INCLUDES) \
		$(KERNEL_SRCS) tests/test_sampling.cu \
		-o $@

$(BUILD_DIR)/test_nccl: tests/test_nccl.cu include/cuda_utils.cuh include/tp_runtime.cuh | $(BUILD_DIR)
	$(NVCC) $(CXXFLAGS) -arch=$(ARCH) $(INCLUDES) \
		tests/test_nccl.cu \
		$(LDFLAGS) -o $@

$(BUILD_DIR)/test_sharding: $(KERNEL_SRCS) $(MODEL_SRCS) tests/test_sharding.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(CXXFLAGS) -arch=$(ARCH) $(INCLUDES) \
		$(KERNEL_SRCS) $(MODEL_SRCS) tests/test_sharding.cu \
		$(LDFLAGS) -o $@

test_kernels: $(BUILD_DIR)/test_kernels

test_sampling: $(BUILD_DIR)/test_sampling

test_nccl: $(BUILD_DIR)/test_nccl

test_sharding: $(BUILD_DIR)/test_sharding

run_tests: test_kernels test_sampling test_sharding
	./$(BUILD_DIR)/test_kernels
	./$(BUILD_DIR)/test_sampling
	./$(BUILD_DIR)/test_sharding

clean:
	rm -rf $(BUILD_DIR)
