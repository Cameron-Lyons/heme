#!/bin/sh
# Purpose: Verifies Blood's compiler rejects invalid linear drops, mismatched tensor/graph/tape types, missing Native capabilities, and forbidden Fs/Unsafe access.
# Needs: Blood on PATH or in $HOME/.blood/bin.
# Run: sh scripts/check-types.sh
set -eu

ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd -P)
PATH="$HOME/.blood/bin:$HOME/.local/bin:$PATH"
export PATH

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

mkdir "$work/probe"
for entry in workspace.blood package.blood package.lock heme cuda examples apps; do
  if [ -e "$ROOT/$entry" ]; then
    cp -R "$ROOT/$entry" "$work/probe/"
  fi
done
cd "$work/probe"

check_flags=""
if [ "${BLOOD_TOOLCHAIN:-}" != "local" ]; then
  check_flags="--frozen"
fi

probes=0

reject_probe() {
  name=$1
  target=$2
  pattern=$3
  source=$4

  printf '%s\n' "$source" > "$target"
  # shellcheck disable=SC2086 # Word-splitting check_flags is intentional when empty.
  if blood check $check_flags "$target" >log 2>&1; then
    echo "FAIL [$name]: compiler unexpectedly accepted invalid program" >&2
    cat "$target" >&2
    rm -f "$target"
    exit 1
  fi
  rm -f "$target"
  if ! grep -Eq "$pattern" log; then
    echo "FAIL [$name]: rejected, but diagnostic did not match /$pattern/" >&2
    cat log >&2
    exit 1
  fi
  probes=$((probes + 1))
}

# 1. Dropping a linear heme.cuda.Session without consuming via Session.close.
reject_probe \
  "linear_drop_session" \
  "examples/_type_probe.blood" \
  'linear_not_consumed.*demo\.probe\.drop_session' \
  'namespace demo.probe
pub fn drop_session(g: heme.Graph) needs { heme.cuda.Native } fails { heme.cuda.Error, heme.Error } {
    let _s = heme.cuda.Session.open(g, "./libheme_reference.so", 0)?
}'

# 2. Dropping a linear heme.cuda.Comm without consuming via Comm.close.
reject_probe \
  "linear_drop_comm" \
  "examples/_type_probe.blood" \
  'linear_not_consumed.*demo\.probe\.drop_comm' \
  'namespace demo.probe
pub fn drop_comm(s: heme.cuda.Session, id: heme.cuda.CommId) needs { heme.cuda.Native } fails { heme.cuda.Error } {
    let _c = heme.cuda.Comm.init_rank(s, 1, 0, id)?
}'

# 3. Double-closing / use-after-move of a linear heme.cuda.Session.
reject_probe \
  "linear_double_close_session" \
  "examples/_type_probe.blood" \
  'use_after_move.*demo\.probe\.double_close_session' \
  'namespace demo.probe
pub fn double_close_session(move s: heme.cuda.Session) needs { heme.cuda.Native } {
    heme.cuda.Session.close(move s)
    heme.cuda.Session.close(move s)
}'

# 4. Passing heme.Tensor where heme.Node is expected.
reject_probe \
  "tensor_as_node" \
  "examples/_type_probe.blood" \
  'type_mismatch.*expected `heme\.Node`, found `heme\.Tensor`.*demo\.probe\.tensor_as_node' \
  'namespace demo.probe
pub fn tensor_as_node(mut g: heme.Graph, x: heme.Node, t: heme.Tensor) -> heme.Node fails { heme.Error } {
    g.add(x, t)?
}'

# 5. Passing heme.Node where heme.Var (Tape) is expected.
reject_probe \
  "node_as_var" \
  "examples/_type_probe.blood" \
  'type_mismatch.*expected `heme\.Var`, found `heme\.Node`.*demo\.probe\.node_as_var' \
  'namespace demo.probe
pub fn node_as_var(mut tape: heme.Tape, a: heme.Var, n: heme.Node) -> heme.Var fails { heme.Error } {
    tape.add(a, n)?
}'

# 6. Calling a heme.cuda Native-requiring function without needs/provide { heme.cuda.Native }.
reject_probe \
  "missing_cuda_native_cap" \
  "examples/_type_probe.blood" \
  'service_wiring.*heme\.cuda\.Native.*demo\.probe\.missing_native' \
  'namespace demo.probe
pub fn missing_native(g: heme.Graph) fails { heme.cuda.Error, heme.Error } {
    let s = heme.cuda.Session.open(g, "./libheme_reference.so", 0)?
    defer heme.cuda.Session.close(move s)
}'

# 7. Providing host filesystem access inside pure caps: [] package `heme`.
reject_probe \
  "fs_in_pure_caps_heme" \
  "heme/_type_probe.blood" \
  'service_wiring.*package does not declare capability `\.Fs`.*heme\.fs_in_pure_pkg' \
  'namespace heme
test "fs_in_pure_pkg" {
    provide { std.sys.Host } {
        let _ = std.sys.Fs.read("README.md")?
    }
}'

# 8. Providing forbidden std.Unsafe inside pure caps: [] package `heme`.
reject_probe \
  "unsafe_in_pure_caps_heme" \
  "heme/_type_probe.blood" \
  'service_wiring.*package does not declare capability `\.Unsafe`.*heme\.unsafe_in_pure_pkg' \
  'namespace heme
pub fn unsafe_in_pure_pkg() {
    provide { std.Unsafe } {
        let _ = 1
    }
}'

echo "Verified ${probes} compile-time type, linearity, and capability rejection probes."
