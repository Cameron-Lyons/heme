#!/usr/bin/env python3
# Purpose: Validates Heme numerical operators (matmul, softmax, layernorm, conv2d, AdamW) and binary interchange formats (SafeTensors v1, CRC32 checkpoints, ONNX opset 18) against an independent Python stdlib oracle.
# Needs: Python 3 and Blood on PATH or in $HOME/.blood/bin (optional NumPy cross-check).
# Run: python3 scripts/check_oracle.py
"""External Python 3 stdlib numerical & binary-interchange reference oracle for Heme."""

from __future__ import annotations

import json
import math
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[1]

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None


# --- Independent SafeTensors v1 binary codec ---

DTYPE_FMT = {
    "F32": ("<f", 4),
    "F16": ("<e", 2),
    "I32": ("<i", 4),
}


def encode_safetensors(
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> bytes:
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(payload)
        payload.extend(raw)
        end = len(payload)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, end],
        }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload)


def decode_safetensors(
    blob: bytes,
) -> tuple[dict[str, str], dict[str, tuple[str, list[int], bytes]], bytes]:
    if len(blob) < 8:
        raise AssertionError(f"SafeTensors blob too short: {len(blob)} bytes")
    (header_len,) = struct.unpack_from("<Q", blob, 0)
    if header_len == 0 or 8 + header_len > len(blob):
        raise AssertionError(
            f"Invalid SafeTensors header length {header_len} for {len(blob)}-byte file"
        )
    header = json.loads(blob[8 : 8 + header_len].decode("utf-8"))
    if not isinstance(header, dict):
        raise AssertionError("SafeTensors header must be a JSON object")

    payload = blob[8 + header_len :]
    metadata: dict[str, str] = {}
    spans: list[tuple[int, int, str]] = []
    tensors: dict[str, tuple[str, list[int], bytes]] = {}

    for key, val in header.items():
        if key == "__metadata__":
            if not isinstance(val, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in val.items()
            ):
                raise AssertionError(f"Malformed __metadata__ object: {val!r}")
            metadata = dict(val)
            continue
        if not isinstance(val, dict):
            raise AssertionError(f"Malformed tensor header for {key!r}")
        dtype = val["dtype"]
        shape = val["shape"]
        offsets = val["data_offsets"]
        if not (isinstance(offsets, list) and len(offsets) == 2):
            raise AssertionError(f"Malformed data_offsets for {key!r}: {offsets!r}")
        start, end = int(offsets[0]), int(offsets[1])
        if start < 0 or end < start or end > len(payload):
            raise AssertionError(
                f"Out-of-bounds offsets [{start}, {end}] for {key!r} (payload {len(payload)})"
            )
        spans.append((start, end, key))
        tensors[key] = (dtype, [int(d) for d in shape], payload[start:end])

    # SafeTensors v1 requires contiguous, non-overlapping spans covering the entire payload.
    spans.sort()
    cursor = 0
    for start, end, key in spans:
        if start != cursor:
            raise AssertionError(
                f"Non-contiguous SafeTensors payload at {key!r}: expected offset {cursor}, got {start}"
            )
        cursor = end
    if cursor != len(payload):
        raise AssertionError(
            f"Trailing SafeTensors payload bytes: covered {cursor} of {len(payload)}"
        )
    return metadata, tensors, payload


def pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def unpack_f32(raw: bytes) -> list[float]:
    if len(raw) % 4 != 0:
        raise AssertionError(f"F32 buffer length {len(raw)} not divisible by 4")
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def pack_f16(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}e", *vals)


def unpack_f16(raw: bytes) -> list[float]:
    if len(raw) % 2 != 0:
        raise AssertionError(f"F16 buffer length {len(raw)} not divisible by 2")
    return list(struct.unpack(f"<{len(raw) // 2}e", raw))


def pack_i32(vals: list[int]) -> bytes:
    return struct.pack(f"<{len(vals)}i", *vals)


def unpack_i32(raw: bytes) -> list[int]:
    if len(raw) % 4 != 0:
        raise AssertionError(f"I32 buffer length {len(raw)} not divisible by 4")
    return list(struct.unpack(f"<{len(raw) // 4}i", raw))


# --- Minimal independent Protobuf v3 wire decoder for ONNX ModelProto validation ---


def read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise AssertionError("Truncated protobuf varint")
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
        if shift > 63:
            raise AssertionError("Overflowing protobuf varint")


def decode_proto_fields(buf: bytes) -> list[tuple[int, int, int | bytes]]:
    fields: list[tuple[int, int, int | bytes]] = []
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if field_num == 0:
            raise AssertionError("Invalid protobuf field number 0")
        if wire_type == 0:
            v, pos = read_varint(buf, pos)
            fields.append((field_num, wire_type, v))
        elif wire_type == 1:
            if pos + 8 > n:
                raise AssertionError("Truncated protobuf 64-bit fixed field")
            fields.append((field_num, wire_type, buf[pos : pos + 8]))
            pos += 8
        elif wire_type == 2:
            length, pos = read_varint(buf, pos)
            if pos + length > n:
                raise AssertionError("Truncated protobuf length-delimited field")
            fields.append((field_num, wire_type, buf[pos : pos + length]))
            pos += length
        elif wire_type == 5:
            if pos + 4 > n:
                raise AssertionError("Truncated protobuf 32-bit fixed field")
            fields.append((field_num, wire_type, buf[pos : pos + 4]))
            pos += 4
        else:
            raise AssertionError(f"Unsupported protobuf wire type {wire_type}")
    return fields


def validate_onnx_model(blob: bytes, expected_graph_name: str) -> None:
    top = decode_proto_fields(blob)
    ir_versions = [v for f, w, v in top if f == 1 and w == 0 and isinstance(v, int)]
    if not ir_versions or ir_versions[0] < 7:
        raise AssertionError(f"Unexpected ONNX ir_version: {ir_versions!r}")

    opsets: list[int] = []
    for f, w, v in top:
        if f == 8 and w == 2 and isinstance(v, bytes):
            for sf, sw, sv in decode_proto_fields(v):
                if sf == 2 and sw == 0 and isinstance(sv, int):
                    opsets.append(sv)
    if 18 not in opsets:
        raise AssertionError(f"Expected ONNX opset 18 in opset_import, got {opsets!r}")

    graphs = [v for f, w, v in top if f == 7 and w == 2 and isinstance(v, bytes)]
    if len(graphs) != 1:
        raise AssertionError(f"Expected 1 ONNX GraphProto, got {len(graphs)}")
    gfields = decode_proto_fields(graphs[0])

    gnames = [
        v.decode("utf-8") for f, w, v in gfields if f == 2 and w == 2 and isinstance(v, bytes)
    ]
    if gnames != [expected_graph_name]:
        raise AssertionError(f"Expected ONNX graph name {expected_graph_name!r}, got {gnames!r}")

    nodes = [v for f, w, v in gfields if f == 1 and w == 2 and isinstance(v, bytes)]
    initializers = [v for f, w, v in gfields if f == 5 and w == 2 and isinstance(v, bytes)]
    inputs = [v for f, w, v in gfields if f == 11 and w == 2 and isinstance(v, bytes)]
    outputs = [v for f, w, v in gfields if f == 12 and w == 2 and isinstance(v, bytes)]
    if not (nodes and initializers and inputs and outputs):
        raise AssertionError(
            f"Incomplete ONNX graph: nodes={len(nodes)} init={len(initializers)} "
            f"in={len(inputs)} out={len(outputs)}"
        )

    op_types: list[str] = []
    for node_bytes in nodes:
        for nf, nw, nv in decode_proto_fields(node_bytes):
            if nf == 4 and nw == 2 and isinstance(nv, bytes):
                op_types.append(nv.decode("utf-8"))
    if "Conv" not in op_types:
        raise AssertionError(f"Expected fused Conv node in ONNX export, got ops {op_types!r}")


# --- Independent Python stdlib numerical reference operators ---


def ref_matmul(a: list[float], m: int, k: int, b: list[float], n: int) -> list[float]:
    out = [0.0] * (m * n)
    for i in range(m):
        for j in range(n):
            acc = 0.0
            for p in range(k):
                acc += a[i * k + p] * b[p * n + j]
            out[i * n + j] = acc
    return out


def ref_log_softmax_and_softmax(
    logits: list[float], rows: int, cols: int
) -> tuple[list[float], list[float]]:
    lsm: list[float] = []
    sm: list[float] = []
    for r in range(rows):
        row = logits[r * cols : (r + 1) * cols]
        mx = max(row)
        shifted = [x - mx for x in row]
        exps = [math.exp(x) for x in shifted]
        s = sum(exps)
        log_s = math.log(s)
        lsm.extend(x - log_s for x in shifted)
        sm.extend(e / s for e in exps)
    return lsm, sm


def ref_layernorm(
    x: list[float],
    rows: int,
    cols: int,
    scale: list[float],
    bias: list[float],
    eps: float,
) -> list[float]:
    out: list[float] = []
    for r in range(rows):
        row = x[r * cols : (r + 1) * cols]
        mean = sum(row) / cols
        var = sum((v - mean) ** 2 for v in row) / cols
        inv_std = 1.0 / math.sqrt(var + eps)
        for c in range(cols):
            out.append((row[c] - mean) * inv_std * scale[c] + bias[c])
    return out


def ref_conv2d_nhwc(
    x: list[float],
    n: int,
    h: int,
    w: int,
    cin: int,
    kernel: list[float],
    kh: int,
    kw: int,
    cout: int,
    bias: list[float],
    stride: int,
    pad: int,
) -> list[float]:
    oh = (h + 2 * pad - kh) // stride + 1
    ow = (w + 2 * pad - kw) // stride + 1
    out = [0.0] * (n * oh * ow * cout)
    for bi in range(n):
        for oy in range(oh):
            for ox in range(ow):
                for oc in range(cout):
                    acc = bias[oc]
                    for ky in range(kh):
                        iy = oy * stride - pad + ky
                        if iy < 0 or iy >= h:
                            continue
                        for kx in range(kw):
                            ix = ox * stride - pad + kx
                            if ix < 0 or ix >= w:
                                continue
                            for ic in range(cin):
                                xv = x[((bi * h + iy) * w + ix) * cin + ic]
                                kv = kernel[((ky * kw + kx) * cin + ic) * cout + oc]
                                acc += xv * kv
                    out[((bi * oh + oy) * ow + ox) * cout + oc] = acc
    return out


def ref_adamw_steps(
    x: list[float],
    w0: list[float],
    y: list[float],
    rows: int,
    in_dim: int,
    out_dim: int,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    steps: int,
) -> tuple[list[float], list[float]]:
    """Reference AdamW over MSE loss = mean((x @ w - y)^2)."""
    w = list(w0)
    m_buf = [0.0] * len(w)
    v_buf = [0.0] * len(w)
    losses: list[float] = []
    scale = 2.0 / (rows * out_dim)

    for t in range(1, steps + 1):
        pred = ref_matmul(x, rows, in_dim, w, out_dim)
        diff = [pred[i] - y[i] for i in range(rows * out_dim)]
        loss = sum(d * d for d in diff) / (rows * out_dim)
        losses.append(loss)

        # dLoss/dW = X^T @ (2 / N * (X @ W - Y))
        grad = [0.0] * (in_dim * out_dim)
        for i in range(in_dim):
            for j in range(out_dim):
                acc = 0.0
                for r in range(rows):
                    acc += x[r * in_dim + i] * (scale * diff[r * out_dim + j])
                grad[i * out_dim + j] = acc

        c1 = 1.0 - beta1**t
        c2 = 1.0 - beta2**t
        for idx in range(len(w)):
            g = grad[idx]
            m_buf[idx] = beta1 * m_buf[idx] + (1.0 - beta1) * g
            v_buf[idx] = beta2 * v_buf[idx] + (1.0 - beta2) * (g * g)
            m_hat = m_buf[idx] / c1
            v_hat = v_buf[idx] / c2
            direction = m_hat / (math.sqrt(v_hat) + eps)
            w[idx] = w[idx] - lr * (direction + weight_decay * w[idx])

    return losses, w


def assert_allclose(
    name: str,
    expected: list[float],
    actual: list[float],
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> float:
    if len(expected) != len(actual):
        raise AssertionError(f"{name}: length mismatch ({len(expected)} vs {len(actual)})")
    max_err = 0.0
    for i, (e, a) in enumerate(zip(expected, actual)):
        if not math.isfinite(a):
            raise AssertionError(f"{name}[{i}]: non-finite value {a}")
        err = abs(e - a)
        max_err = max(max_err, err)
        tol = atol + rtol * abs(e)
        if err > tol:
            raise AssertionError(
                f"{name}[{i}]: expected {e:.8g}, got {a:.8g} (|err|={err:.3e} > tol={tol:.3e})"
            )
    return max_err


def cross_check_numpy(
    a: list[float],
    b: list[float],
    logits: list[float],
    ref_mm: list[float],
    ref_sm: list[float],
) -> None:
    if np is None:
        return
    np_mm = (np.array(a, dtype=np.float64).reshape(3, 4) @ np.array(b, dtype=np.float64).reshape(4, 5)).ravel().tolist()
    assert_allclose("numpy_cross_check.matmul", ref_mm, np_mm, atol=1e-12, rtol=1e-12)
    lg = np.array(logits, dtype=np.float64).reshape(2, 5)
    lg = lg - lg.max(axis=1, keepdims=True)
    np_sm = (np.exp(lg) / np.exp(lg).sum(axis=1, keepdims=True)).ravel().tolist()
    assert_allclose("numpy_cross_check.softmax", ref_sm, np_sm, atol=1e-12, rtol=1e-12)


BLOOD_ORACLE_PROBE = r"""namespace demo.oracle

pub fn main() -> u8 needs { std.sys.Env, std.sys.Fs, std.sys.Stdio } fails { heme.Error, std.sys.IoError } {
    let args = std.os.args()
    if args.len() != 4 {
        std.sys.Stdio.eprintln("usage: oracle <in.safetensors> <out.safetensors> <ckpt.safetensors> <model.onnx>")
        return 2
    }
    let in_path = args[0]
    let out_path = args[1]
    let ckpt_path = args[2]
    let onnx_path = args[3]

    let st_in = heme.SafeTensorsFile.decode(std.sys.Fs.read(in_path)?)?
    assert st_in.metadata_value("oracle") == .Some("heme-python-v1")

    // 1. Matmul
    let gm = heme.Graph.new()
    let ma = gm.data(st_in.tensor("matmul.a")?)
    let mb = gm.data(st_in.tensor("matmul.b")?)
    let mc = gm.matmul(ma, mb)?
    gm.forward()?
    let matmul_out = gm.read(mc)?

    // 2. LogSoftmax & Softmax
    let gs = heme.Graph.new()
    let sl = gs.data(st_in.tensor("softmax.logits")?)
    let slsm = gs.log_softmax(sl, 1)?
    let ssm = gs.softmax(sl, 1)?
    gs.forward()?
    let lsm_out = gs.read(slsm)?
    let sm_out = gs.read(ssm)?

    // 3. LayerNorm
    let gl = heme.Graph.new()
    let lx = gl.data(st_in.tensor("ln.x")?)
    let ln = heme.LayerNorm.new(mut gl, 4, 1.0e-5)?
    gl.assign(ln.scale, st_in.tensor("ln.scale")?)?
    gl.assign(ln.bias, st_in.tensor("ln.bias")?)?
    let ly = ln.forward(mut gl, lx)?
    gl.forward()?
    let ln_out = gl.read(ly)?

    // 4. Conv2d (NHWC) + ONNX export
    let gc = heme.Graph.new()
    let cx = gc.input(st_in.tensor("conv.x")?)
    let cw = gc.parameter(st_in.tensor("conv.w")?)
    let cb = gc.parameter(st_in.tensor("conv.b")?)
    let win = heme.Window { height: 3, width: 3, stride: 1, padding: 1 }
    let conv_feat = gc.conv2d_with(cx, cw, win, 1)?
    let cy = gc.add(conv_feat, cb)?
    gc.forward()?
    let conv_out = gc.read(cy)?
    std.sys.Fs.write(onnx_path, gc.export_onnx([cy], "oracle_conv2d")?)?

    // 5. AdamW (2 steps) + CRC32 SafeTensors checkpoint export
    let ga = heme.Graph.new()
    let ax = ga.data(st_in.tensor("adam.x")?)
    let aw = ga.parameter(st_in.tensor("adam.w0")?)
    let ay = ga.data(st_in.tensor("adam.y")?)
    let apred = ga.matmul(ax, aw)?
    let adiff = ga.sub(apred, ay)?
    let aloss = ga.mean(ga.square(adiff)?)?
    ga.minimize(aloss, .Adam {
        lr: 0.1,
        beta1: 0.9,
        beta2: 0.999,
        epsilon: 1.0e-8,
        weight_decay: 0.01,
    })?
    let loss0 = ga.train_step()?
    let loss1 = ga.train_step()?
    let adam_w = ga.read(aw)?
    let adam_losses = heme.Tensor.new([2], [loss0, loss1])?
    std.sys.Fs.write(ckpt_path, ga.checkpoint()?)?

    // 6. Round-trip F16 and I32 tensors read from Python's SafeTensors input
    let f16_in = st_in.tensor("dtype.f16_vals")?
    let i32_in = st_in.tensor("dtype.i32_vals")?

    let st_out = heme.SafeTensorsFile.new()
    st_out.insert_metadata("oracle", "heme-blood-v1")
    st_out.insert("matmul.out", heme.TypedTensor.from_tensor(matmul_out, .F32))
    st_out.insert("softmax.log_out", heme.TypedTensor.from_tensor(lsm_out, .F32))
    st_out.insert("softmax.out", heme.TypedTensor.from_tensor(sm_out, .F32))
    st_out.insert("ln.out", heme.TypedTensor.from_tensor(ln_out, .F32))
    st_out.insert("conv.out", heme.TypedTensor.from_tensor(conv_out, .F32))
    st_out.insert("adam.losses", heme.TypedTensor.from_tensor(adam_losses, .F32))
    st_out.insert("adam.w", heme.TypedTensor.from_tensor(adam_w, .F32))
    st_out.insert("dtype.f16_out", heme.TypedTensor.from_tensor(f16_in, .F16))
    st_out.insert("dtype.i32_out", heme.TypedTensor.from_tensor(i32_in, .I32))
    std.sys.Fs.write(out_path, st_out.encode()?)?
    0
}
"""


def find_blood_bin() -> str:
    env_path = os.environ.get("PATH", "")
    extra = [
        str(pathlib.Path.home() / ".blood" / "bin"),
        str(pathlib.Path.home() / ".local" / "bin"),
    ]
    search_path = os.pathsep.join([env_path, *extra])
    found = shutil.which("blood", path=search_path)
    if not found:
        raise RuntimeError("Could not find `blood` executable on PATH, ~/.blood/bin, or ~/.local/bin")
    return found


def main() -> int:
    blood = find_blood_bin()

    # Deterministic test vectors (all exact finite floats).
    mm_a = [
        0.5, -1.25, 2.0, 0.75,
        -0.5, 1.5, -0.25, 2.25,
        1.0, 0.25, -1.75, 0.5,
    ]
    mm_b = [
        1.25, -0.5, 0.75, 2.0, -1.0,
        -0.75, 1.0, 0.25, -0.5, 1.5,
        0.5, 0.5, -1.25, 0.75, 0.25,
        -1.0, 1.75, 0.5, -0.25, 0.75,
    ]
    logits = [
        100.0, 101.5, 99.0, 100.25, 98.5,
        -50.0, -49.25, -51.5, -48.75, -50.1,
    ]
    ln_x = [1.5, -2.0, 0.5, 4.0, -3.5, 0.25, 1.75, -0.5]
    ln_scale = [1.2, 0.8, -0.5, 2.0]
    ln_bias = [0.1, -0.2, 0.3, -0.4]

    conv_x = [((i * 7 + 3) % 19 - 9) * 0.25 for i in range(1 * 4 * 4 * 2)]
    conv_w = [((i * 5 + 1) % 13 - 6) * 0.2 for i in range(3 * 3 * 2 * 2)]
    conv_b = [0.35, -0.45]

    adam_x = [1.0, -0.5, 0.25, 1.5]
    adam_w0 = [0.4, -0.3, 0.8, -0.6, 0.2, -0.1]
    adam_y = [1.0, 0.0, -0.5, -0.25, 0.75, 0.5]

    f16_vals = [0.5, -1.25, 3.5, 0.0]
    i32_vals = [-7, 0, 42, 1024]

    # Independent Python stdlib reference outputs.
    ref_mm = ref_matmul(mm_a, 3, 4, mm_b, 5)
    ref_lsm, ref_sm = ref_log_softmax_and_softmax(logits, 2, 5)
    ref_ln = ref_layernorm(ln_x, 2, 4, ln_scale, ln_bias, 1e-5)
    ref_conv = ref_conv2d_nhwc(conv_x, 1, 4, 4, 2, conv_w, 3, 3, 2, conv_b, 1, 1)
    ref_losses, ref_w = ref_adamw_steps(
        adam_x, adam_w0, adam_y, 2, 2, 3, 0.1, 0.9, 0.999, 1e-8, 0.01, 2
    )
    cross_check_numpy(mm_a, mm_b, logits, ref_mm, ref_sm)

    in_blob = encode_safetensors(
        {
            "matmul.a": ("F32", [3, 4], pack_f32(mm_a)),
            "matmul.b": ("F32", [4, 5], pack_f32(mm_b)),
            "softmax.logits": ("F32", [2, 5], pack_f32(logits)),
            "ln.x": ("F32", [2, 4], pack_f32(ln_x)),
            "ln.scale": ("F32", [4], pack_f32(ln_scale)),
            "ln.bias": ("F32", [4], pack_f32(ln_bias)),
            "conv.x": ("F32", [1, 4, 4, 2], pack_f32(conv_x)),
            "conv.w": ("F32", [3, 3, 2, 2], pack_f32(conv_w)),
            "conv.b": ("F32", [2], pack_f32(conv_b)),
            "adam.x": ("F32", [2, 2], pack_f32(adam_x)),
            "adam.w0": ("F32", [2, 3], pack_f32(adam_w0)),
            "adam.y": ("F32", [2, 3], pack_f32(adam_y)),
            "dtype.f16_vals": ("F16", [4], pack_f16(f16_vals)),
            "dtype.i32_vals": ("I32", [4], pack_i32(i32_vals)),
        },
        metadata={"oracle": "heme-python-v1", "suite": "numerical-and-interchange"},
    )

    with tempfile.TemporaryDirectory(prefix="heme-oracle-") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        probe_ws = tmp / "ws"
        probe_ws.mkdir()
        for entry in ("workspace.blood", "package.blood", "package.lock", "heme", "cuda", "examples", "apps"):
            src = ROOT / entry
            if src.exists():
                dst = probe_ws / entry
                if src.is_dir():
                    shutil.copytree(src, dst)
                else:
                    shutil.copy2(src, dst)

        (probe_ws / "examples" / "_oracle_probe.blood").write_text(
            BLOOD_ORACLE_PROBE, encoding="utf-8"
        )

        in_path = tmp / "inputs.safetensors"
        out_path = tmp / "outputs.safetensors"
        ckpt_path = tmp / "checkpoint.safetensors"
        onnx_path = tmp / "model.onnx"
        in_path.write_bytes(in_blob)

        cmd = [blood, "run"]
        if os.environ.get("BLOOD_TOOLCHAIN") != "local":
            cmd.append("--frozen")
        cmd.extend(
            [
                "demo.oracle.main",
                "--",
                str(in_path),
                str(out_path),
                str(ckpt_path),
                str(onnx_path),
            ]
        )
        proc = subprocess.run(cmd, cwd=probe_ws, capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            raise RuntimeError(f"Blood oracle probe failed with exit code {proc.returncode}")

        # Validate Heme-exported SafeTensors v1 outputs and numerical parity.
        out_meta, out_tensors, _ = decode_safetensors(out_path.read_bytes())
        assert out_meta.get("oracle") == "heme-blood-v1", f"unexpected output metadata: {out_meta}"

        def check_f32(key: str, shape: list[int], expected: list[float]) -> float:
            dt, sh, raw = out_tensors[key]
            assert dt == "F32" and sh == shape, f"{key}: expected F32 {shape}, got {dt} {sh}"
            return assert_allclose(key, expected, unpack_f32(raw))

        max_err = max(
            check_f32("matmul.out", [3, 5], ref_mm),
            check_f32("softmax.log_out", [2, 5], ref_lsm),
            check_f32("softmax.out", [2, 5], ref_sm),
            check_f32("ln.out", [2, 4], ref_ln),
            check_f32("conv.out", [1, 4, 4, 2], ref_conv),
            check_f32("adam.losses", [2], ref_losses),
            check_f32("adam.w", [2, 3], ref_w),
        )

        f16_dt, f16_sh, f16_raw = out_tensors["dtype.f16_out"]
        assert f16_dt == "F16" and f16_sh == [4], f"unexpected F16 round-trip: {f16_dt} {f16_sh}"
        assert unpack_f16(f16_raw) == f16_vals, f"F16 round-trip mismatch: {unpack_f16(f16_raw)}"

        i32_dt, i32_sh, i32_raw = out_tensors["dtype.i32_out"]
        assert i32_dt == "I32" and i32_sh == [4], f"unexpected I32 round-trip: {i32_dt} {i32_sh}"
        assert unpack_i32(i32_raw) == i32_vals, f"I32 round-trip mismatch: {unpack_i32(i32_raw)}"

        # Validate Heme CRC32 SafeTensors checkpoint against Python's zlib.crc32.
        ckpt_meta, ckpt_tensors, ckpt_payload = decode_safetensors(ckpt_path.read_bytes())
        assert ckpt_tensors, "checkpoint must contain parameter and optimizer state tensors"
        assert "heme_version" in ckpt_meta and "optimizer" in ckpt_meta, (
            f"missing checkpoint metadata keys: {ckpt_meta}"
        )
        expected_crc = zlib.crc32(ckpt_payload) & 0xFFFFFFFF
        assert ckpt_meta.get("crc32") == str(expected_crc), (
            f"checkpoint CRC32 mismatch: metadata={ckpt_meta.get('crc32')} vs zlib={expected_crc}"
        )

        # Validate Heme-exported ONNX opset 18 ModelProto wire format.
        validate_onnx_model(onnx_path.read_bytes(), "oracle_conv2d")

    np_note = " (+ NumPy cross-check)" if np is not None else " (stdlib only)"
    print(
        f"Oracle OK{np_note}: matmul, log_softmax, softmax, layernorm, conv2d, AdamW "
        f"(max |err|={max_err:.2e}), SafeTensors v1 F32/F16/I32, checkpoint CRC32, "
        "and ONNX opset 18 verified."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
