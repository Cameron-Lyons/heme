# Contributing to Heme

Thank you for contributing to Heme! Please read our
[Code of Conduct](CODE_OF_CONDUCT.md) and [Security Policy](SECURITY.md) before
opening an issue or pull request.

## Before writing code

Open an issue first for non-trivial changes: describe the bug, missing operator,
performance opportunity, or ABI proposal and how it fits Heme's architecture.
Link your pull request to the issue it resolves (`Closes #<number>`).

## Local setup

You need the Blood toolchain version pinned in `workspace.blood` (currently
**0.0.26**), a C11/C++20 compiler (`clang`/`gcc` and `clang++`/`g++`), and
Python 3 (stdlib only). Optional GPU backends require CUDA 13 (`nvcc`),
Apple Xcode (Metal), ROCm (`hipcc`), or Vulkan + `glslc`.

```sh
git clone https://github.com/Cameron-Lyons/heme.git
cd heme
blood pkg fetch --frozen
make verify BLOOD_FLAGS=--frozen
```

## Focused verification commands

Run the smallest relevant check while iterating, then run `make verify` before
opening a pull request:

| Check | Command |
| --- | --- |
| Hygiene, SHA pins, ABI parity & style | `make check-hygiene` |
| Script registry & docs table | `make check-scripts` |
| Zero-finding Blood lint (`lexicon: true`) | `make check-lint BLOOD_FLAGS=--frozen` |
| Compile-time linearity, type & capability probes | `make check-types` |
| External Python numerical & format oracle | `make check-oracle` |
| Zero-allocation CPU benchmark budgets | `make check-budgets BLOOD_FLAGS=--frozen` |
| Host C++ reference & CUDA kernel body tests | `make test-native test-kernels` |
| Full sanitizer, guard, and VM test lanes | `make test-sanitizers BLOOD_FLAGS=--frozen` |
| Multi-arch CUDA zero-spill gate (`sm_75`–`sm_120`) | `make check-cuda` |
| VitePress documentation site & API build | `make docs` |

See [docs/reference/scripts.md](docs/reference/scripts.md) for details on every
script in `scripts/`.

## Code and style invariants

Heme enforces strict invariants in `scripts/hygiene.py` and `blood-lint.json`:

- **Pure core**: `heme/` declares `caps: []`, zero FFI, and zero `unsafe`.
- **Blood style**: LF line endings only, no trailing whitespace, no trailing
  semicolons, `.clone()` instead of zero-arg `.copy()`, zero lint findings
  (errors, warnings, and advice), and `///` doc comments on all `pub` items.
- **Tuned kernels**: Blood kernel files starting with `// Kernel:` must include
  valid `// Reference: <path>#<symbol>` and `// Test: <path>#<title>` lines
  immediately followed by `namespace ...`.
- **ABI v4 parity**: any change to `cuda/api.h` must stay bit-for-bit aligned
  with `cuda/abi.blood`, `cuda/bridge.c`, `cuda/package.blood`, and all native
  backends under `backends/`.
- **Zero-allocation budgets**: all 9 benchmarks in `examples/bench.blood` must
  remain at `0` heap allocations and `0` buffer copies per iteration.
- **GitHub Actions pinning**: every external `uses:` in `.github/**/*.yml` must
  be pinned to a full 40-character commit SHA.

## Commit messages

Every commit on `main` is read by `.github/workflows/auto-tag.yml` using
[Conventional Commits](https://www.conventionalcommits.org/):

- `feat:` bumps the minor version.
- `fix:`, `perf:`, `docs:`, `refactor:`, `test:`, `build:`, `ci:`, `chore:`,
  and `revert:` bump the patch version.
- `feat!:` / `fix!:` or a `BREAKING CHANGE:` footer bumps the major version.
- Include `[skip release]` in a commit message only when intentionally skipping
  automated tagging.

## License

By contributing, you agree that your contributions are licensed under Heme's
[MIT License](LICENSE).
