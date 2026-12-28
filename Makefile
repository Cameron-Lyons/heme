# Prefer a system toolkit. The optional uv installation is confined to the user cache.
CUDA_CACHE ?= $(HOME)/.cache/heme/cuda-tools
CACHED_CUDA := $(CUDA_CACHE)/nvidia/cu13
NVCC ?= $(or $(shell command -v nvcc 2>/dev/null),$(CACHED_CUDA)/bin/nvcc)
CUDA_ARCH ?= sm_75
CUDA_FLAGS ?=
CXX ?= c++
NATIVE := cuda/native
HEADERS := $(NATIVE)/api.h $(NATIVE)/engine.hpp $(NATIVE)/math.hpp
ifeq ($(NVCC),$(CACHED_CUDA)/bin/nvcc)
CUBLAS ?= -l:libcublas.so.13 -Xlinker -rpath -Xlinker $(CACHED_CUDA)/lib
else
CUBLAS ?= -lcublas
endif

.PHONY: test bench cuda cuda-toolkit
test:
	blood test

bench:
	blood bench --samples 15 --warmup-ms 75 --min-ms 10

cuda: build/libheme_cuda.so

cuda-toolkit:
	uv pip install --target "$(CUDA_CACHE)" 'nvidia-cuda-nvcc>=13,<14' \
		'nvidia-cuda-cccl>=13,<14' 'nvidia-cublas>=13,<14'

build:
	mkdir -p $@

build/libheme_cuda.so: $(NATIVE)/backend.cu $(NATIVE)/gemm.hpp $(NATIVE)/kernels.cuh $(HEADERS) | build
	@test -x "$(NVCC)" || command -v "$(NVCC)" >/dev/null || \
		{ echo 'Install a CUDA toolkit or run make cuda-toolkit first.'; exit 1; }
	"$(NVCC)" -std=c++17 -O3 -arch=$(CUDA_ARCH) -shared -Xcompiler=-fPIC \
		$(CUDA_FLAGS) $< $(CUBLAS) -o $@

.PHONY: test-native test-cuda
build/libheme_reference.so: cuda/tests/reference.cpp $(HEADERS) | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -shared -fPIC $< -o $@

build/gemm-test: cuda/tests/gemm.cpp $(NATIVE)/gemm.hpp $(NATIVE)/math.hpp $(NATIVE)/api.h | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror $< -o $@

test-native: build/libheme_reference.so build/gemm-test
	./build/gemm-test
	blood run demo.parity.main -- ./build/libheme_reference.so

test-cuda: cuda
	blood run demo.parity.main -- ./build/libheme_cuda.so

.PHONY: test-kernels
build/kernel-test: cuda/tests/kernels.cpp $(NATIVE)/kernels.cuh $(HEADERS) | build
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror -pthread $< -o $@

test-kernels: build/kernel-test
	./build/kernel-test

.PHONY: verify
verify: build
	blood pkg fetch
	blood check
	blood lint
	blood test --release
	blood test heme/property_tests.blood --release --seeds 1024
	blood build demo.xor.main -o build/xor
	blood build demo.stripes.main -o build/stripes
	blood build demo.checkpoint.main -o build/checkpoint
	blood build demo.cuda.main -o build/cuda-demo
	./build/xor
	./build/stripes
	./build/checkpoint
	$(MAKE) test-native test-kernels
