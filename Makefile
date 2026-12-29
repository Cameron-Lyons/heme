# --- Toolchain and CUDA configuration ---
# Prefer a system toolkit. The optional uv installation is confined to the user cache.
CUDA_CACHE ?= $(HOME)/.cache/heme/cuda-tools
CACHED_CUDA := $(CUDA_CACHE)/nvidia/cu13
NVCC ?= $(or $(shell command -v nvcc 2>/dev/null),$(CACHED_CUDA)/bin/nvcc)
CUDA_ARCH ?= sm_75
CUDA_ARCHS ?= sm_75 sm_80 sm_89 sm_90 sm_120
CUDA_FLAGS ?=
BLOOD_FLAGS ?=
CXX ?= c++

ifeq ($(NVCC),$(CACHED_CUDA)/bin/nvcc)
CUBLAS ?= -l:libcublas.so.13 -l:libcublasLt.so.13 -Xlinker -rpath -Xlinker $(CACHED_CUDA)/lib
else
CUBLAS ?= -lcublas -lcublasLt
endif

# --- Native backend dependency sets ---
NATIVE := cuda/native
METAL_NATIVE := metal/native
CORE_HEADERS := \
	$(NATIVE)/api.h \
	$(NATIVE)/engine.hpp \
	$(NATIVE)/math.hpp \
	$(NATIVE)/pool.hpp
KERNEL_HEADERS := \
	$(NATIVE)/kernels.cuh \
	$(NATIVE)/kernels/common.cuh \
	$(NATIVE)/kernels/elementwise.cuh \
	$(NATIVE)/kernels/indexing.cuh \
	$(NATIVE)/kernels/reduce.cuh \
	$(NATIVE)/kernels/softmax.cuh \
	$(NATIVE)/kernels/layernorm.cuh \
	$(NATIVE)/kernels/attention.cuh \
	$(NATIVE)/kernels/fused.cuh \
	$(NATIVE)/kernels/mlp2.cuh \
	$(NATIVE)/kernels/optimizer.cuh
FUSION_HEADERS := \
	$(NATIVE)/fusion.cuh \
	$(NATIVE)/fusion/predicates.cuh \
	$(NATIVE)/fusion/state.cuh \
	$(NATIVE)/fusion/layers.cuh \
	$(NATIVE)/fusion/matmul.cuh \
	$(NATIVE)/fusion/ops.cuh \
	$(NATIVE)/fusion/optimizers.cuh \
	$(NATIVE)/fusion/mlp2.cuh
CUDA_HEADERS := \
	$(CORE_HEADERS) \
	$(KERNEL_HEADERS) \
	$(FUSION_HEADERS) \
	$(NATIVE)/gemm.hpp \
	$(NATIVE)/gemm_lt.cuh \
	$(NATIVE)/launch.cuh \
	$(NATIVE)/graph_cache.hpp \
	$(NATIVE)/dag.cuh

# --- Targets ---
.PHONY: help test bench cuda cuda-toolkit metal test-native test-kernels test-cuda \
	test-metal test-sanitizers check-lint check-budgets check-cuda verify clean

help:
	@printf 'Targets:\n'
	@printf '  test             Run workspace Blood tests\n'
	@printf '  bench            Run CPU micro-benchmarks\n'
	@printf '  cuda             Build build/libheme_cuda.so (CUDA_ARCH=%s)\n' '$(CUDA_ARCH)'
	@printf '  cuda-toolkit     Install CUDA 13 compiler/cuBLAS wheels into %s\n' '$(CUDA_CACHE)'
	@printf '  metal            Build build/libheme_metal.dylib (macOS Apple Metal + MPS)\n'
	@printf '  test-native      Run host C++ reference parity and cuBLAS layout tests\n'
	@printf '  test-kernels     Run synchronized C++20 host tests of CUDA kernel bodies\n'
	@printf '  test-cuda        Build CUDA library and run GPU parity tests\n'
	@printf '  test-metal       Build Metal library and run Apple GPU parity tests\n'
	@printf '  test-sanitizers  Run Blood and native C/C++ sanitizer, guard and VM lanes\n'
	@printf '  check-lint       Assert zero Blood lint errors, warnings and advice findings\n'
	@printf '  check-budgets    Assert zero heap allocations and buffer copies across CPU benchmarks\n'
	@printf '  check-cuda       Compile CUDA backend across %s with -Werror and zero-spill checks\n' '$(CUDA_ARCHS)'
	@printf '  verify           Run full CPU, example, native and kernel verification suite\n'
	@printf '  clean            Remove generated build artifacts\n'

test:
	blood test $(BLOOD_FLAGS)

bench:
	blood bench $(BLOOD_FLAGS) --samples 15 --warmup-ms 75 --min-ms 10

cuda: build/libheme_cuda.so

metal: build/libheme_metal.dylib

cuda-toolkit:
	uv pip install --target "$(CUDA_CACHE)" 'nvidia-cuda-nvcc>=13,<14' \
		'nvidia-cuda-cccl>=13,<14' 'nvidia-cublas>=13,<14'

build:
	mkdir -p $@

build/libheme_cuda.so: $(NATIVE)/backend.cu $(CUDA_HEADERS) | build
	@test -x "$(NVCC)" || command -v "$(NVCC)" >/dev/null || \
		{ echo 'Install a CUDA toolkit or run make cuda-toolkit first.'; exit 1; }
	"$(NVCC)" -std=c++17 -O3 -arch=$(CUDA_ARCH) -shared -Xcompiler=-fPIC \
		$(CUDA_FLAGS) $< $(CUBLAS) -o $@

build/metal_kernels.inc: $(METAL_NATIVE)/kernels.metal | build
	python3 -c 'import pathlib, sys; data = pathlib.Path(sys.argv[1]).read_bytes(); body = ",".join(str(b) for b in data) + ",0"; pathlib.Path(sys.argv[2]).write_text("static const unsigned char kHemeMetalSourceBytes[] = {" + body + "};\n", encoding="utf-8")' $< $@

build/libheme_metal.dylib: $(METAL_NATIVE)/backend.mm build/metal_kernels.inc $(CORE_HEADERS) | build
	clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Werror -shared -fPIC \
		-I build $< -framework Metal -framework MetalPerformanceShaders -framework Foundation -o $@

build/libheme_reference.so: cuda/tests/reference.cpp $(CORE_HEADERS) | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -shared -fPIC $< -o $@

build/gemm-test: cuda/tests/gemm.cpp $(NATIVE)/gemm.hpp $(NATIVE)/math.hpp $(NATIVE)/api.h | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror $< -o $@

build/kernel-test: cuda/tests/kernels.cpp $(KERNEL_HEADERS) $(CORE_HEADERS) | build
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror -pthread $< -o $@

test-native: build/libheme_reference.so build/gemm-test
	./build/gemm-test
	blood run $(BLOOD_FLAGS) demo.parity.main -- ./build/libheme_reference.so

test-kernels: build/kernel-test
	./build/kernel-test

test-cuda: cuda
	blood run $(BLOOD_FLAGS) demo.parity.main -- ./build/libheme_cuda.so

test-metal: metal
	blood run $(BLOOD_FLAGS) demo.parity.main -- ./build/libheme_metal.dylib

check-lint:
	@rc=0; out="$$(blood lint $(BLOOD_FLAGS) --json)" || rc=$$?; \
	printf '%s' "$$out" | python3 -c '\
import json, sys; \
rc = int(sys.argv[1]); \
text = sys.stdin.read(); \
data = json.loads(text) if text.strip() else {}; \
count = data.get("count"); \
findings = data.get("findings", []); \
assert rc == 0 and count == 0 and not findings, \
    f"blood lint failed (exit {rc}): {json.dumps(data, indent=2) if data else text}"; \
print("Verified 0 lint findings (errors, warnings, and advice).")' "$$rc"

check-budgets:
	@out="$$(blood bench $(BLOOD_FLAGS) --samples 2 --warmup-ms 5 --min-ms 1 --json)" && \
	printf '%s' "$$out" | python3 -c '\
import json, sys; \
data = json.load(sys.stdin); \
assert data.get("ok") is True, f"bench failed: {data}"; \
benches = data.get("benchmarks", []); \
assert len(benches) == 9, f"expected 9 benchmarks, got {len(benches)}"; \
bad = [ \
    (b["name"], {k: b["stats"][k] for k in ("allocs_per_iter", "heap_bytes_per_iter", "buffer_copies_per_iter")}) \
    for b in benches \
    if any(b["stats"][k] != 0 for k in ("allocs_per_iter", "heap_bytes_per_iter", "buffer_copies_per_iter")) \
]; \
assert not bad, f"non-zero benchmark budgets: {bad}"; \
print(f"Verified 0 allocs and 0 buffer copies across {len(benches)} CPU benchmarks.")'

test-sanitizers: build
	BLOOD_TEST_VM=1 blood test $(BLOOD_FLAGS)
	blood test $(BLOOD_FLAGS) --guard
	blood test $(BLOOD_FLAGS) --guard=underflow
	blood test $(BLOOD_FLAGS) --asan
	blood test $(BLOOD_FLAGS) --release --asan
	blood test $(BLOOD_FLAGS) --ubsan
	blood test $(BLOOD_FLAGS) --release --ubsan
	noaslr=""; command -v setarch >/dev/null 2>&1 && noaslr="setarch $$(uname -m) -R"; \
		$$noaslr blood test $(BLOOD_FLAGS) --tsan && \
		$$noaslr blood test $(BLOOD_FLAGS) --release --tsan
	blood test $(BLOOD_FLAGS) heme/property_tests.blood --release --seeds 4096
	mkdir -p build/san
	for cc in gcc clang; do \
		"$$cc" -std=c11 -O2 -Wall -Wextra -Werror -fPIC -c cuda/bridge.c -o "build/san/bridge_$$cc.o" || exit 1; \
	done
	noaslr=""; command -v setarch >/dev/null 2>&1 && noaslr="setarch $$(uname -m) -R"; \
	for cxx in g++ clang++; do \
		"$$cxx" -std=c++17 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer cuda/tests/gemm.cpp -o "build/san/gemm_$$cxx" && "./build/san/gemm_$$cxx" || exit 1; \
		"$$cxx" -std=c++20 -O2 -g -Wall -Wextra -Werror -pthread -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer cuda/tests/kernels.cpp -o "build/san/kernels_asan_$$cxx" && "./build/san/kernels_asan_$$cxx" || exit 1; \
		"$$cxx" -std=c++20 -O2 -g -Wall -Wextra -Werror -pthread -fsanitize=thread -fno-omit-frame-pointer cuda/tests/kernels.cpp -o "build/san/kernels_tsan_$$cxx" && $$noaslr "./build/san/kernels_tsan_$$cxx" || exit 1; \
	done
	clang++ -std=c++17 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -shared -fPIC cuda/tests/reference.cpp -o build/san/libheme_ref_asan.so
	blood build $(BLOOD_FLAGS) --asan demo.parity.main -o build/san/parity_asan
	./build/san/parity_asan ./build/san/libheme_ref_asan.so
	clang++ -std=c++17 -O2 -g -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -shared -fPIC cuda/tests/reference.cpp -o build/san/libheme_ref_ubsan.so
	blood build $(BLOOD_FLAGS) --ubsan demo.parity.main -o build/san/parity_ubsan
	./build/san/parity_ubsan ./build/san/libheme_ref_ubsan.so
	g++ -std=c++17 -O2 -g -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -shared -fPIC cuda/tests/reference.cpp -lubsan -o build/san/libheme_ref_gcc_ubsan.so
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
			$(CUDA_FLAGS) $(NATIVE)/backend.cu $(CUBLAS) -o "$$out" >"$$log" 2>&1; then \
			cat "$$log" >&2; exit 1; \
		fi; \
		nm -D --defined-only "$$out" | grep -q ' T heme_backend_v1$$' || \
			{ echo "Missing heme_backend_v1 export for $$arch" >&2; exit 1; }; \
		python3 -c '\
import re, sys; \
arch, text = sys.argv[1], open(sys.argv[2]).read(); \
entries = re.findall(r"Compiling entry function .*? for .+?\n", text); \
frames = re.findall(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", text); \
assert entries and len(frames) == len(entries), f"{arch}: expected matching ptxas entry/frame lines ({len(entries)} vs {len(frames)})"; \
bad = [(int(s), int(st), int(ld)) for s, st, ld in frames if int(s) or int(st) or int(ld)]; \
assert not bad, f"{arch}: non-zero stack/spill metrics: {bad}"; \
print(f"Verified {arch}: {len(entries)} kernels, 0 bytes stack frame, 0 bytes spill.")' "$$arch" "$$log" || \
			{ cat "$$log" >&2; exit 1; }; \
	done

verify: build
	blood pkg fetch $(BLOOD_FLAGS)
	blood check $(BLOOD_FLAGS)
	$(MAKE) check-lint
	$(MAKE) build/libheme_reference.so
	blood test $(BLOOD_FLAGS) --release
	blood test $(BLOOD_FLAGS) heme/property_tests.blood --release --seeds 1024
	blood build $(BLOOD_FLAGS) demo.xor.main -o build/xor
	blood build $(BLOOD_FLAGS) demo.stripes.main -o build/stripes
	blood build $(BLOOD_FLAGS) demo.checkpoint.main -o build/checkpoint
	blood build $(BLOOD_FLAGS) demo.cuda.main -o build/cuda-demo
	./build/xor
	./build/stripes
	./build/checkpoint
	$(MAKE) test-native test-kernels

clean:
	rm -rf build
