NVCC     ?= nvcc
ARCH     ?= native
CXXFLAGS ?= -O3 -std=c++17
INCLUDES  = -Iinclude

BUILD_DIR = build

KERNEL_SRCS = \
	src/kernels/embedding.cu \
	src/kernels/layernorm.cu

.PHONY: all test_kernels run_tests clean

all: test_kernels

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

test_kernels: $(BUILD_DIR) $(KERNEL_SRCS) tests/test_kernels.cu include/kernels.cuh include/cuda_utils.cuh
	$(NVCC) $(CXXFLAGS) -arch=$(ARCH) $(INCLUDES) \
		$(KERNEL_SRCS) tests/test_kernels.cu \
		-o $(BUILD_DIR)/test_kernels

run_tests: test_kernels
	./$(BUILD_DIR)/test_kernels

clean:
	rm -rf $(BUILD_DIR)
