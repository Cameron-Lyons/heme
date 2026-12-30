# Heme Fuzzing Harnesses

This directory contains deterministic fuzz corpus harnesses and continuous `libFuzzer` entrypoints for both Heme's pure-Blood binary parsers and the C/C++ ABI v4.1 native HAL boundary.

## 1. Pure-Blood Binary Parser Fuzz Harness (`fuzz/fuzz_parsers.blood`)

Exercises all 16 binary parsers under tight `IoParserLimits` and `ParserLimits` against degenerate, truncated, PRNG-mutated, and adversarial bomb payloads (including oversized SafeTensors headers, GGUF huge tensor counts, NumPy TB shapes, Snappy decompression bombs, PNG dimension bombs, Parquet footer overflows, and malicious PyTorch `os.system` pickle opcodes):

- Model & weight codecs: **ONNX**, **GGUF**, **SafeTensors**, **PyTorch (`.pt`/`.pth`)**, **NumPy (`.npy`/`.npz`)**
- Tabular & archive codecs: **Parquet**, **Apache Arrow IPC**, **TAR / WebDataset**
- Image & audio codecs: **PNG**, **JPEG**, **WebP**, **GIF**, **TIFF**, **WAV**, **FLAC**, **MP3**

Run with:

```sh
make test-fuzz
```

## 2. Native HAL ABI v4.1 Fuzzer (`fuzz/fuzz_abi_v4.cpp`)

Fuzzes `open`, `set_options`, `append`, `append_typed`, `update`, `forward`, `train`, `read`, `write`, `memory_stats`, `profile`, `buf_alloc`, `exec_eager_op`, `dlpack_export`/`dlpack_import`, and `ipc_export_handle`/`ipc_import_handle` against `build/libheme_reference.so` (or any HAL shared library).

### Standalone deterministic mode (CI / `make test-fuzz`)

```sh
make test-fuzz
```

### Continuous `libFuzzer` + ASan/UBSan mode

```sh
make build/libheme_reference.so
clang++ -std=c++17 -O2 -g -Wall -Wextra -Werror \
  -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer \
  fuzz/fuzz_abi_v4.cpp -ldl -o build/fuzz-abi-v4-libfuzzer
HEME_FUZZ_BACKEND=./build/libheme_reference.so \
  ./build/fuzz-abi-v4-libfuzzer -max_total_time=60
```
