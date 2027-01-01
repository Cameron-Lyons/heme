# --- Toolchain and GPU backend configuration ---
# Prefer a system toolkit. The optional uv installation is confined to the user cache.
CUDA_CACHE ?= $(HOME)/.cache/heme/cuda-tools
CACHED_CUDA := $(CUDA_CACHE)/nvidia/cu13
NVCC ?= $(or $(shell command -v nvcc 2>/dev/null),$(CACHED_CUDA)/bin/nvcc)
CUDA_ARCH ?= sm_75
CUDA_ARCHS ?= sm_75 sm_80 sm_89 sm_90 sm_120
CUDA_FLAGS ?=
USE_NCCL ?= 0
USE_RCCL ?= 0
USE_HIPBLASLT ?= 0
USE_CBLAS ?= 0
USE_WEBGPU_STATIC ?= 0
HIPCC ?= $(shell command -v hipcc 2>/dev/null)
ROCM_FLAGS ?=
GLSLC ?= $(shell command -v glslc 2>/dev/null)
VULKAN_FLAGS ?=
CPU_FLAGS ?=
OPENCL_FLAGS ?=
WEBGPU_FLAGS ?=
BLOOD_FLAGS ?=
CC ?= cc
CXX ?= c++
PYTHON ?= python3
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
RT_LIB :=
else
RT_LIB := -lrt
endif

ifeq ($(USE_NCCL),1)
NCCL_FLAGS := -DHEME_USE_NCCL
NCCL_LIBS := -lnccl
else
NCCL_FLAGS :=
NCCL_LIBS :=
endif

ifeq ($(USE_RCCL),1)
RCCL_FLAGS := -DHEME_USE_RCCL
RCCL_LIBS := -lrccl
else
RCCL_FLAGS :=
RCCL_LIBS :=
endif

ifeq ($(USE_HIPBLASLT),1)
HIPBLASLT_FLAGS := -DHEME_USE_HIPBLASLT
HIPBLASLT_LIBS := -lhipblaslt
else
HIPBLASLT_FLAGS :=
HIPBLASLT_LIBS :=
endif

ifeq ($(USE_CBLAS),1)
CBLAS_FLAGS := -DHEME_USE_CBLAS
CBLAS_LIBS := -lcblas
else
CBLAS_FLAGS :=
CBLAS_LIBS :=
endif

ifeq ($(USE_WEBGPU_STATIC),1)
WEBGPU_LINK_FLAGS := -DHEME_WEBGPU_STATIC_LINK
WEBGPU_LIBS := -lwgpu_native
else
WEBGPU_LINK_FLAGS :=
WEBGPU_LIBS := -ldl
endif

ifeq ($(NVCC),$(CACHED_CUDA)/bin/nvcc)
CUBLAS ?= -l:libcublas.so.13 -l:libcublasLt.so.13 -Xlinker -rpath -Xlinker $(CACHED_CUDA)/lib
else
CUBLAS ?= -lcublas -lcublasLt
endif

# --- Native backend dependency sets ---
BACKEND_COMMON := backends/common
CUDA_BACKEND := backends/cuda
METAL_BACKEND := backends/metal
ROCM_BACKEND := backends/rocm
VULKAN_BACKEND := backends/vulkan
CPU_BACKEND := backends/cpu
OPENCL_BACKEND := backends/opencl
WEBGPU_BACKEND := backends/webgpu
BACKEND_TESTS := backends/tests

CORE_HEADERS := \
	cuda/api.h \
	$(BACKEND_COMMON)/dlpack.h \
	$(BACKEND_COMMON)/dlpack_util.hpp \
	$(BACKEND_COMMON)/engine.hpp \
	$(BACKEND_COMMON)/host_comm.hpp \
	$(BACKEND_COMMON)/math.hpp \
	$(BACKEND_COMMON)/patterns.hpp \
	$(BACKEND_COMMON)/pool.hpp \
	$(BACKEND_COMMON)/shm_region.hpp

CUDA_KERNEL_HEADERS := \
	$(CUDA_BACKEND)/kernels.cuh \
	$(CUDA_BACKEND)/kernels/common.cuh \
	$(CUDA_BACKEND)/kernels/cast.cuh \
	$(CUDA_BACKEND)/kernels/elementwise.cuh \
	$(CUDA_BACKEND)/kernels/indexing.cuh \
	$(CUDA_BACKEND)/kernels/reduce.cuh \
	$(CUDA_BACKEND)/kernels/softmax.cuh \
	$(CUDA_BACKEND)/kernels/layernorm.cuh \
	$(CUDA_BACKEND)/kernels/attention.cuh \
	$(CUDA_BACKEND)/kernels/conv.cuh \
	$(CUDA_BACKEND)/kernels/quant.cuh \
	$(CUDA_BACKEND)/kernels/moe.cuh \
	$(CUDA_BACKEND)/kernels/fused.cuh \
	$(CUDA_BACKEND)/kernels/mlp2.cuh \
	$(CUDA_BACKEND)/kernels/optimizer.cuh

CUDA_FUSION_HEADERS := \
	$(CUDA_BACKEND)/fusion.cuh \
	$(CUDA_BACKEND)/fusion/predicates.cuh \
	$(CUDA_BACKEND)/fusion/state.cuh \
	$(CUDA_BACKEND)/fusion/layers.cuh \
	$(CUDA_BACKEND)/fusion/matmul.cuh \
	$(CUDA_BACKEND)/fusion/ops.cuh \
	$(CUDA_BACKEND)/fusion/optimizers.cuh \
	$(CUDA_BACKEND)/fusion/mlp2.cuh

CUDA_HEADERS := \
	$(CORE_HEADERS) \
	$(CUDA_KERNEL_HEADERS) \
	$(CUDA_FUSION_HEADERS) \
	$(CUDA_BACKEND)/gemm.hpp \
	$(CUDA_BACKEND)/gemm_lt.cuh \
	$(CUDA_BACKEND)/launch.cuh \
	$(CUDA_BACKEND)/nccl.cuh \
	$(CUDA_BACKEND)/graph_cache.hpp \
	$(CUDA_BACKEND)/dag.cuh

VULKAN_SHADERS := \
	$(VULKAN_BACKEND)/shaders/common.glsl \
	$(VULKAN_BACKEND)/shaders/exact_ops.glsl \
	$(VULKAN_BACKEND)/shaders/elementwise.comp \
	$(VULKAN_BACKEND)/shaders/structural.comp \
	$(VULKAN_BACKEND)/shaders/reduce.comp \
	$(VULKAN_BACKEND)/shaders/softmax.comp \
	$(VULKAN_BACKEND)/shaders/indexing.comp \
	$(VULKAN_BACKEND)/shaders/gemm.comp \
	$(VULKAN_BACKEND)/shaders/validate.comp \
	$(VULKAN_BACKEND)/shaders/v4_ops.comp \
	$(VULKAN_BACKEND)/shaders/fused.comp \
	$(VULKAN_BACKEND)/shaders/attention.comp \
	$(VULKAN_BACKEND)/shaders/optimizer.comp \
	$(VULKAN_BACKEND)/shaders/attention_bwd.comp \
	$(VULKAN_BACKEND)/shaders/f64_ops.comp \
	$(VULKAN_BACKEND)/shaders/storage16.comp \
	$(VULKAN_BACKEND)/shaders/gemm_coopmat.comp

# --- Targets ---
.PHONY: help test bench cli docs cuda cuda-toolkit metal rocm vulkan cpu opencl webgpu \
	c-bindings test-python test-fuzz test-native test-kernels test-cuda test-metal \
	test-rocm test-vulkan test-cpu test-sanitizers check-hygiene check-lint check-budgets \
	check-types check-scripts check-oracle check-cuda verify clean

CLI_ENTRY := $(shell sed -nE 's/^[[:space:]]*entry:[[:space:]]*"([^"]+)"[[:space:]]*$$/\1/p' apps/heme/package.blood 2>/dev/null)

help:
	@printf 'Targets:\n'
	@printf '  test             Run workspace Blood tests\n'
	@printf '  bench            Run CPU micro-benchmarks\n'
	@printf '  cli              Build release Heme CLI binary into build/heme\n'
	@printf '  docs             Install and build the VitePress documentation site in docs/\n'
	@printf '  cuda             Build build/libheme_cuda.so (CUDA_ARCH=%s, USE_NCCL=%s)\n' '$(CUDA_ARCH)' '$(USE_NCCL)'
	@printf '  cuda-toolkit     Install CUDA 13 compiler/cuBLAS wheels into %s\n' '$(CUDA_CACHE)'
	@printf '  metal            Build build/libheme_metal.dylib (macOS Apple Metal + MPS)\n'
	@printf '  rocm             Build build/libheme_rocm.so (AMD ROCm HIP + rocBLAS, USE_RCCL=%s, USE_HIPBLASLT=%s)\n' '$(USE_RCCL)' '$(USE_HIPBLASLT)'
	@printf '  vulkan           Build build/libheme_vulkan.so (Vulkan 1.1 compute)\n'
	@printf '  cpu              Build build/libheme_cpu.so (multi-threaded SIMD CPU HAL, USE_CBLAS=%s)\n' '$(USE_CBLAS)'
	@printf '  opencl           Build build/libheme_opencl.so (OpenCL 1.2+ HAL via dynamic ICD)\n'
	@printf '  webgpu           Build build/libheme_webgpu.so (WebGPU HAL, USE_WEBGPU_STATIC=%s)\n' '$(USE_WEBGPU_STATIC)'
	@printf '  c-bindings       Build build/libheme_c.so and run C11 bindings unit tests\n'
	@printf '  test-python      Run Python bindings unittest suite (NumPy & DLPack v1.0)\n'
	@printf '  test-fuzz        Run Blood binary-parser fuzz corpus and C++ ABI v4 fuzzer\n'
	@printf '  test-native      Run host C++ reference parity and cuBLAS layout tests\n'
	@printf '  test-kernels     Run synchronized C++20 host tests of CUDA kernel bodies\n'
	@printf '  test-cuda        Build CUDA library and run GPU parity tests\n'
	@printf '  test-metal       Build Metal library and run Apple GPU parity tests\n'
	@printf '  test-rocm        Build ROCm library and run AMD GPU parity tests\n'
	@printf '  test-vulkan      Build Vulkan library and run Vulkan GPU parity tests\n'
	@printf '  test-cpu         Build CPU HAL library and run ABI v4 + CPU backend tests\n'
	@printf '  test-sanitizers  Run Blood and native C/C++ sanitizer, guard and VM lanes\n'
	@printf '  check-hygiene    Verify versions, ABI parity, Blood style, docs links and CI workflows\n'
	@printf '  check-lint       Assert zero Blood lint errors, warnings and advice findings\n'
	@printf '  check-budgets    Assert zero heap allocations and buffer copies across CPU benchmarks\n'
	@printf '  check-types      Run compile-time negative probes for linearity, types and capabilities\n'
	@printf '  check-scripts    Verify script metadata headers match docs/reference/scripts.md\n'
	@printf '  check-oracle     Validate numerical operators and binary interchange against Python oracle\n'
	@printf '  check-cuda       Compile CUDA backend across %s with -Werror and zero-spill checks\n' '$(CUDA_ARCHS)'
	@printf '  verify           Run full CPU, example, oracle, native and kernel verification suite\n'
	@printf '  clean            Remove generated build artifacts\n'

test:
	blood test $(BLOOD_FLAGS)

bench:
	blood bench $(BLOOD_FLAGS) --samples 15 --warmup-ms 75 --min-ms 10

cli: build
	@test -n "$(CLI_ENTRY)" || { echo 'apps/heme/package.blood not found or missing entry.'; exit 1; }
	blood build $(BLOOD_FLAGS) --release $(CLI_ENTRY) -o build/heme

docs:
	cd docs && npm ci && npm run build

cuda: build/libheme_cuda.so

metal: build/libheme_metal.dylib

rocm: build/libheme_rocm.so

vulkan: build/libheme_vulkan.so

cpu: build/libheme_cpu.so

opencl: build/libheme_opencl.so

webgpu: build/libheme_webgpu.so

cuda-toolkit:
	uv pip install --target "$(CUDA_CACHE)" 'nvidia-cuda-nvcc>=13,<14' \
		'nvidia-cuda-cccl>=13,<14' 'nvidia-cublas>=13,<14'

build:
	mkdir -p $@

# --- Native backend builds ---
build/libheme_cuda.so: $(CUDA_BACKEND)/backend.cu $(CUDA_HEADERS) | build
	@test -x "$(NVCC)" || command -v "$(NVCC)" >/dev/null || \
		{ echo 'Install a CUDA toolkit or run make cuda-toolkit first.'; exit 1; }
	"$(NVCC)" -std=c++17 -O3 -arch=$(CUDA_ARCH) -shared -Xcompiler=-fPIC \
		$(NCCL_FLAGS) $(CUDA_FLAGS) $< $(CUBLAS) $(NCCL_LIBS) -o $@

build/metal_kernels.inc: $(METAL_BACKEND)/kernels.metal scripts/embed_metal.py | build
	$(PYTHON) scripts/embed_metal.py $< $@

build/libheme_metal.dylib: $(METAL_BACKEND)/backend.mm build/metal_kernels.inc $(CORE_HEADERS) | build
	clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Werror -shared -fPIC \
		-I build $< -framework Metal -framework MetalPerformanceShaders \
		-framework Foundation -o $@

build/libheme_rocm.so: $(ROCM_BACKEND)/backend.hip $(wildcard $(ROCM_BACKEND)/v41_kernels.hpp $(ROCM_BACKEND)/v41_hipblaslt.hpp) $(CORE_HEADERS) | build
	@test -n "$(HIPCC)" || { echo 'Install ROCm (hipcc + rocBLAS) first.'; exit 1; }
	"$(HIPCC)" -std=c++17 -O3 -shared -fPIC -Wall -Wextra -Werror \
		$(RCCL_FLAGS) $(HIPBLASLT_FLAGS) $(ROCM_FLAGS) $< -lrocblas $(RCCL_LIBS) $(HIPBLASLT_LIBS) -o $@

build/vulkan_shaders.inc: $(VULKAN_SHADERS) scripts/compile_vulkan.py | build
	@test -n "$(GLSLC)" || { echo 'Install shaderc (glslc) to compile Vulkan SPIR-V shaders.'; exit 1; }
	$(PYTHON) scripts/compile_vulkan.py $(VULKAN_BACKEND)/shaders $@ "$(GLSLC)"

build/libheme_vulkan.so: $(VULKAN_BACKEND)/backend.cpp $(VULKAN_BACKEND)/vk_abi.h build/vulkan_shaders.inc $(CORE_HEADERS) | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -shared -fPIC -I build $(VULKAN_FLAGS) $< -lvulkan -o $@

build/libheme_cpu.so: $(CPU_BACKEND)/backend.cpp $(CORE_HEADERS) | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -pthread -shared -fPIC \
		$(CBLAS_FLAGS) $(CPU_FLAGS) $< -ldl $(RT_LIB) $(CBLAS_LIBS) -o $@

build/libheme_opencl.so: $(OPENCL_BACKEND)/backend.cpp $(wildcard $(OPENCL_BACKEND)/kernels_embed.h) $(CORE_HEADERS) | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -pthread -shared -fPIC \
		$(OPENCL_FLAGS) $< -ldl -o $@

build/libheme_webgpu.so: $(WEBGPU_BACKEND)/backend.cpp $(wildcard $(WEBGPU_BACKEND)/wgpu_abi.h $(WEBGPU_BACKEND)/shaders_embed.h) $(CORE_HEADERS) | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -pthread -shared -fPIC \
		$(WEBGPU_LINK_FLAGS) $(WEBGPU_FLAGS) $< $(WEBGPU_LIBS) -o $@

# --- Embeddable C11 and Python bindings ---
build/libheme_c.so: bindings/c/heme_c.c bindings/c/heme_c.h cuda/api.h $(BACKEND_COMMON)/dlpack.h | build
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fPIC -shared $< -ldl -o $@

build/test-heme-c: bindings/c/test_heme_c.c build/libheme_c.so bindings/c/heme_c.h | build
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror $< -Lbuild -lheme_c -Wl,-rpath,'$$ORIGIN' -lm -o $@

c-bindings: build/libheme_c.so build/libheme_reference.so build/test-heme-c
	./build/test-heme-c ./build/libheme_reference.so

test-python: build/libheme_c.so build/libheme_reference.so
	$(PYTHON) -m unittest discover -s bindings/python/tests -v

# --- Fuzzing harnesses ---
build/fuzz-abi-v4: fuzz/fuzz_abi_v4.cpp $(CORE_HEADERS) | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -DHEME_FUZZ_STANDALONE $< -ldl -o $@

test-fuzz: build/libheme_reference.so build/fuzz-abi-v4
	@tmp="$$(mktemp -d)" && trap 'rm -rf "$$tmp"' EXIT && \
		for entry in workspace.blood package.blood package.lock heme cuda examples apps; do \
			[ -e "$$entry" ] && cp -R "$$entry" "$$tmp/"; \
		done && \
		cp fuzz/fuzz_parsers.blood "$$tmp/examples/_fuzz_parsers.blood" && \
		(cd "$$tmp" && blood test $(BLOOD_FLAGS) examples/_fuzz_parsers.blood)
	./build/fuzz-abi-v4 ./build/libheme_reference.so

# --- Host native tests ---
build/libheme_reference.so: $(BACKEND_TESTS)/reference.cpp $(CORE_HEADERS) | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -shared -fPIC $< -o $@

build/gemm-test: $(BACKEND_TESTS)/gemm.cpp $(CUDA_BACKEND)/gemm.hpp $(BACKEND_COMMON)/math.hpp cuda/api.h | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror $< -o $@

build/abi-v4-test: $(BACKEND_TESTS)/abi_v4.cpp $(BACKEND_TESTS)/test_v4_helpers.hpp $(CORE_HEADERS) | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -pthread $< -ldl -o $@

build/ipc-process-test: $(BACKEND_TESTS)/ipc_process.cpp $(BACKEND_TESTS)/test_v4_helpers.hpp $(CORE_HEADERS) | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -pthread $< -ldl $(RT_LIB) -o $@

build/vulkan-v4-test: $(BACKEND_TESTS)/vulkan_v4.cpp $(BACKEND_TESTS)/test_v4_helpers.hpp $(CORE_HEADERS) | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -pthread $< -ldl -o $@

build/kernel-test: $(BACKEND_TESTS)/kernels.cpp $(CUDA_KERNEL_HEADERS) $(CORE_HEADERS) | build
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror -pthread $< -o $@

test-native: build/libheme_reference.so build/gemm-test build/abi-v4-test build/ipc-process-test
	./build/gemm-test
	./build/abi-v4-test
	./build/ipc-process-test
	blood run $(BLOOD_FLAGS) demo.parity.main -- ./build/libheme_reference.so

test-cpu: cpu build/abi-v4-test build/ipc-process-test
	./build/abi-v4-test ./build/libheme_cpu.so
	./build/ipc-process-test ./build/libheme_cpu.so
	blood run $(BLOOD_FLAGS) demo.parity.main -- ./build/libheme_cpu.so

test-kernels: build/kernel-test
	./build/kernel-test

test-cuda: cuda
	blood run $(BLOOD_FLAGS) demo.parity.main -- ./build/libheme_cuda.so

test-metal: metal build/abi-v4-test build/ipc-process-test
	./build/abi-v4-test ./build/libheme_metal.dylib
	./build/ipc-process-test ./build/libheme_metal.dylib
	blood run $(BLOOD_FLAGS) demo.parity.main -- ./build/libheme_metal.dylib

test-rocm: rocm
	blood run $(BLOOD_FLAGS) demo.parity.main -- ./build/libheme_rocm.so

test-vulkan: vulkan build/libheme_reference.so build/vulkan-v4-test build/abi-v4-test
	./build/vulkan-v4-test ./build/libheme_vulkan.so ./build/libheme_reference.so
	./build/abi-v4-test ./build/libheme_vulkan.so
	blood run $(BLOOD_FLAGS) demo.parity.main -- ./build/libheme_vulkan.so

# --- Quality, budget, sanitizer, and multi-arch CUDA checks ---
check-hygiene:
	$(PYTHON) scripts/hygiene.py

check-lint:
	@rc=0; out="$$(blood lint $(BLOOD_FLAGS) --json)" || rc=$$?; \
	printf '%s' "$$out" | $(PYTHON) scripts/check_lint.py "$$rc"

check-budgets:
	@out="$$(blood bench $(BLOOD_FLAGS) --samples 2 --warmup-ms 5 --min-ms 1 --json)" && \
	printf '%s' "$$out" | $(PYTHON) scripts/check_budgets.py

check-types:
	sh scripts/check-types.sh

check-scripts:
	sh scripts/check-script-registry.sh

check-oracle:
	$(PYTHON) scripts/check_oracle.py

test-sanitizers: build
	BLOOD_NO_VERDICT_CACHE=1 BLOOD_TEST_VM=1 blood test $(BLOOD_FLAGS)
	BLOOD_NO_VERDICT_CACHE=1 blood test $(BLOOD_FLAGS) --guard
	BLOOD_NO_VERDICT_CACHE=1 blood test $(BLOOD_FLAGS) --guard=underflow
	BLOOD_NO_VERDICT_CACHE=1 blood test $(BLOOD_FLAGS) --asan
	BLOOD_NO_VERDICT_CACHE=1 blood test $(BLOOD_FLAGS) --release --asan
	BLOOD_NO_VERDICT_CACHE=1 blood test $(BLOOD_FLAGS) --ubsan
	BLOOD_NO_VERDICT_CACHE=1 blood test $(BLOOD_FLAGS) --release --ubsan
	noaslr=""; command -v setarch >/dev/null 2>&1 && noaslr="setarch $$(uname -m) -R"; \
		BLOOD_NO_VERDICT_CACHE=1 $$noaslr blood test $(BLOOD_FLAGS) --tsan && \
		BLOOD_NO_VERDICT_CACHE=1 $$noaslr blood test $(BLOOD_FLAGS) --release --tsan
	BLOOD_NO_VERDICT_CACHE=1 blood test $(BLOOD_FLAGS) heme/property_tests.blood --release --seeds 4096
	mkdir -p build/san
	for cc in gcc clang; do \
		"$$cc" -std=c11 -O2 -Wall -Wextra -Werror -fPIC -c cuda/bridge.c -o "build/san/bridge_$$cc.o" || exit 1; \
		"$$cc" -std=c11 -O2 -Wall -Wextra -Werror -fPIC -c bindings/c/heme_c.c -o "build/san/heme_c_$$cc.o" || exit 1; \
	done
	noaslr=""; command -v setarch >/dev/null 2>&1 && noaslr="setarch $$(uname -m) -R"; \
	for cxx in g++ clang++; do \
		"$$cxx" -std=c++17 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer $(BACKEND_TESTS)/gemm.cpp -o "build/san/gemm_$$cxx" && "./build/san/gemm_$$cxx" || exit 1; \
		"$$cxx" -std=c++20 -O2 -g -Wall -Wextra -Werror -pthread -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer $(BACKEND_TESTS)/kernels.cpp -o "build/san/kernels_asan_$$cxx" && "./build/san/kernels_asan_$$cxx" || exit 1; \
		"$$cxx" -std=c++20 -O2 -g -Wall -Wextra -Werror -pthread -fsanitize=thread -fno-omit-frame-pointer $(BACKEND_TESTS)/kernels.cpp -o "build/san/kernels_tsan_$$cxx" && $$noaslr "./build/san/kernels_tsan_$$cxx" || exit 1; \
	done
	clang++ -std=c++17 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -shared -fPIC $(BACKEND_TESTS)/reference.cpp -o build/san/libheme_ref_asan.so
	blood build $(BLOOD_FLAGS) --asan demo.parity.main -o build/san/parity_asan
	./build/san/parity_asan ./build/san/libheme_ref_asan.so
	clang++ -std=c++17 -O2 -g -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -shared -fPIC $(BACKEND_TESTS)/reference.cpp -o build/san/libheme_ref_ubsan.so
	blood build $(BLOOD_FLAGS) --ubsan demo.parity.main -o build/san/parity_ubsan
	./build/san/parity_ubsan ./build/san/libheme_ref_ubsan.so
	g++ -std=c++17 -O2 -g -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -shared -fPIC $(BACKEND_TESTS)/reference.cpp -lubsan -o build/san/libheme_ref_gcc_ubsan.so
	blood run $(BLOOD_FLAGS) demo.parity.main -- ./build/san/libheme_ref_gcc_ubsan.so

check-cuda: build
	@test -x "$(NVCC)" || command -v "$(NVCC)" >/dev/null || \
		{ echo 'Install a CUDA toolkit or run make cuda-toolkit first.'; exit 1; }
	mkdir -p build/cuda-check
	for arch in $(CUDA_ARCHS); do \
		out="build/cuda-check/libheme_$$arch.so"; \
		log="build/cuda-check/$$arch.log"; \
		if ! "$(NVCC)" -std=c++17 -O3 -arch="$$arch" -shared -Werror all-warnings \
			-Xcompiler=-fPIC,-Wall,-Wextra,-Werror -Xptxas=-v \
			$(CUDA_FLAGS) $(CUDA_BACKEND)/backend.cu $(CUBLAS) -o "$$out" >"$$log" 2>&1; then \
			cat "$$log" >&2; exit 1; \
		fi; \
		nm -D --defined-only "$$out" | grep -q ' T heme_backend_v1$$' || \
			{ echo "Missing heme_backend_v1 export for $$arch" >&2; exit 1; }; \
		$(PYTHON) scripts/check_cuda_ptxas.py "$$arch" "$$log" || \
			{ cat "$$log" >&2; exit 1; }; \
	done

verify: build
	blood pkg fetch $(BLOOD_FLAGS)
	blood check $(BLOOD_FLAGS)
	$(MAKE) check-hygiene
	$(MAKE) check-scripts
	$(MAKE) check-lint
	$(MAKE) check-types
	$(MAKE) check-oracle
	$(MAKE) build/libheme_reference.so
	BLOOD_NO_VERDICT_CACHE=1 blood test $(BLOOD_FLAGS) --release
	BLOOD_NO_VERDICT_CACHE=1 blood test $(BLOOD_FLAGS) heme/property_tests.blood --release --seeds 1024
	blood build $(BLOOD_FLAGS) demo.xor.main -o build/xor
	blood build $(BLOOD_FLAGS) demo.stripes.main -o build/stripes
	blood build $(BLOOD_FLAGS) demo.checkpoint.main -o build/checkpoint
	blood build $(BLOOD_FLAGS) demo.streaming_io.main -o build/streaming-io
	blood build $(BLOOD_FLAGS) demo.cuda.main -o build/cuda-demo
	./build/xor
	./build/stripes
	./build/checkpoint
	./build/streaming-io
	$(MAKE) test-native test-kernels c-bindings test-python test-fuzz

clean:
	rm -rf build
