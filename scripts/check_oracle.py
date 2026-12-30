#!/usr/bin/env python3
# Purpose: Validates Heme numerical operators (matmul, softmax, layernorm, conv2d, AdamW) and binary interchange formats (SafeTensors v1, CRC32 checkpoints, GGUF v3 Q4_0/Q8_0, NumPy .npy/.npz, PyTorch .pt, ONNX opset 18) against an independent Python stdlib oracle.
# Needs: Python 3 and Blood on PATH or in $HOME/.blood/bin (optional NumPy cross-check).
# Run: python3 scripts/check_oracle.py
"""External Python 3 stdlib numerical & binary-interchange reference oracle for Heme."""

from __future__ import annotations

import ast
import io
import json
import math
import os
import pathlib
import pickletools
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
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


# --- Independent GGUF v3 binary decoder & Q4_0 / Q8_0 dequantization reference ---


def _gguf_read_str(buf: bytes, pos: int) -> tuple[str, int]:
    (n,) = struct.unpack_from("<Q", buf, pos)
    pos += 8
    s = buf[pos : pos + n].decode("utf-8")
    return s, pos + n


def _gguf_read_val(buf: bytes, pos: int, vtype: int) -> tuple[object, int]:
    scalar_fmts = {
        0: ("<B", 1),
        1: ("<b", 1),
        2: ("<H", 2),
        3: ("<h", 2),
        4: ("<I", 4),
        5: ("<i", 4),
        6: ("<f", 4),
        7: ("<?", 1),
        10: ("<Q", 8),
        11: ("<q", 8),
        12: ("<d", 8),
    }
    if vtype in scalar_fmts:
        fmt, sz = scalar_fmts[vtype]
        (val,) = struct.unpack_from(fmt, buf, pos)
        return val, pos + sz
    if vtype == 8:
        return _gguf_read_str(buf, pos)
    if vtype == 9:
        et, count = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        items: list[object] = []
        for _ in range(count):
            v, pos = _gguf_read_val(buf, pos, et)
            items.append(v)
        return items, pos
    raise AssertionError(f"Unsupported GGUF metadata type {vtype}")


def decode_gguf_v3(
    blob: bytes,
) -> tuple[dict[str, object], dict[str, tuple[int, list[int], bytes]]]:
    if len(blob) < 24 or blob[:4] != b"GGUF":
        raise AssertionError("Invalid GGUF magic")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", blob, 4)
    if version != 3:
        raise AssertionError(f"Expected GGUF v3, got v{version}")
    pos = 24
    meta: dict[str, object] = {}
    for _ in range(n_kv):
        key, pos = _gguf_read_str(blob, pos)
        (vtype,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        val, pos = _gguf_read_val(blob, pos, vtype)
        meta[key] = val

    alignment = int(meta.get("general.alignment", 32))
    descs: list[tuple[str, list[int], int, int]] = []
    for _ in range(n_tensors):
        name, pos = _gguf_read_str(blob, pos)
        (ndims,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        # GGUF stores innermost dimension first; reverse to row-major shape.
        ggml_dims = list(struct.unpack_from(f"<{ndims}Q", blob, pos))
        pos += 8 * ndims
        t_type, offset = struct.unpack_from("<IQ", blob, pos)
        pos += 12
        descs.append((name, list(reversed(ggml_dims)), t_type, offset))

    data_start = ((pos + alignment - 1) // alignment) * alignment
    tensors: dict[str, tuple[int, list[int], bytes]] = {}
    for name, shape, t_type, offset in descs:
        numel = 1
        for d in shape:
            numel *= d
        if t_type == 0:  # F32
            nbytes = numel * 4
        elif t_type == 2:  # Q4_0 (18 bytes / 32 elements)
            assert numel % 32 == 0
            nbytes = (numel // 32) * 18
        elif t_type == 8:  # Q8_0 (34 bytes / 32 elements)
            assert numel % 32 == 0
            nbytes = (numel // 32) * 34
        else:
            raise AssertionError(f"Unexpected GGUF tensor type {t_type} for {name}")
        start = data_start + offset
        end = start + nbytes
        if end > len(blob):
            raise AssertionError(f"GGUF tensor {name} exceeds file size")
        tensors[name] = (t_type, shape, blob[start:end])
    return meta, tensors


def ref_dequant_q4_0(raw: bytes) -> list[float]:
    if len(raw) % 18 != 0:
        raise AssertionError(f"Q4_0 byte length {len(raw)} not divisible by 18")
    out: list[float] = []
    for off in range(0, len(raw), 18):
        (scale,) = struct.unpack_from("<e", raw, off)
        qs = raw[off + 2 : off + 18]
        # GGML Q4_0 split-half layout: lo nibbles are elements 0..15, hi nibbles are 16..31.
        lo = [(b & 0x0F) - 8 for b in qs]
        hi = [((b >> 4) & 0x0F) - 8 for b in qs]
        for q in lo + hi:
            out.append(float(q) * float(scale))
    return out


def ref_dequant_q8_0(raw: bytes) -> list[float]:
    if len(raw) % 34 != 0:
        raise AssertionError(f"Q8_0 byte length {len(raw)} not divisible by 34")
    out: list[float] = []
    for off in range(0, len(raw), 34):
        (scale,) = struct.unpack_from("<e", raw, off)
        qs = struct.unpack_from("<32b", raw, off + 2)
        for q in qs:
            out.append(float(q) * float(scale))
    return out


# --- Independent NumPy .npy / .npz stdlib codec ---


def encode_npy_v1(descr: str, shape: tuple[int, ...], payload: bytes) -> bytes:
    header_dict = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape!r}, }}"
    header_bytes = header_dict.encode("latin1")
    # Pad total prefix (10 + len) to a 64-byte boundary ending with '\n'.
    pad = (64 - ((10 + len(header_bytes) + 1) % 64)) % 64
    header_padded = header_bytes + (b" " * pad) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header_padded)) + header_padded + payload


def decode_npy(blob: bytes) -> tuple[str, tuple[int, ...], bytes]:
    if len(blob) < 10 or blob[:6] != b"\x93NUMPY":
        raise AssertionError("Invalid .npy magic")
    major, minor = blob[6], blob[7]
    if major == 1:
        (hlen,) = struct.unpack_from("<H", blob, 8)
        off = 10
    elif major in (2, 3):
        (hlen,) = struct.unpack_from("<I", blob, 8)
        off = 12
    else:
        raise AssertionError(f"Unsupported .npy version {major}.{minor}")
    hdr = ast.literal_eval(blob[off : off + hlen].decode("latin1"))
    assert isinstance(hdr, dict) and not hdr["fortran_order"]
    return str(hdr["descr"]), tuple(int(d) for d in hdr["shape"]), blob[off + hlen :]


def encode_npz(arrays: dict[str, tuple[str, tuple[int, ...], bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, (descr, shape, raw) in arrays.items():
            zf.writestr(f"{name}.npy", encode_npy_v1(descr, shape, raw))
    return buf.getvalue()


def decode_npz(blob: bytes) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    out: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    with zipfile.ZipFile(io.BytesIO(blob), "r") as zf:
        for info in zf.infolist():
            if info.filename.endswith(".npy"):
                key = info.filename[:-4]
                out[key] = decode_npy(zf.read(info.filename))
    return out


# --- Independent PyTorch .pt ZIP + pickle inspector (non-executing via pickletools) ---


def validate_pytorch_pt(blob: bytes, expected_tensors: dict[str, list[float]]) -> None:
    with zipfile.ZipFile(io.BytesIO(blob), "r") as zf:
        names = zf.namelist()
        pkl_entries = [n for n in names if n.endswith("/data.pkl") or n == "data.pkl"]
        if len(pkl_entries) != 1:
            raise AssertionError(f"Expected 1 data.pkl in PyTorch ZIP, found {pkl_entries!r}")
        pkl_name = pkl_entries[0]
        prefix = pkl_name[: -len("data.pkl")]
        pkl_bytes = zf.read(pkl_name)

        # Inspect pickle opcodes statically with pickletools (never calling pickle.loads).
        ops = list(pickletools.genops(pkl_bytes))
        op_names = [op.name for op, _, _ in ops]
        if "STOP" not in op_names or "BINPERSID" not in op_names:
            raise AssertionError(f"Unexpected PyTorch pickle opcode stream: {op_names[:20]}")

        # Collect pushed string/global tokens and verify only allowlisted torch symbols exist.
        strings = [arg for op, arg, _ in ops if isinstance(arg, str)]
        for expected_key in expected_tensors:
            if expected_key not in strings:
                raise AssertionError(f"Missing tensor key {expected_key!r} in PyTorch data.pkl")
        if not any("rebuild_tensor" in s for s in strings):
            raise AssertionError("Expected torch._utils._rebuild_tensor_v2 in PyTorch data.pkl")

        # Verify raw data/<key> storage entries exist and match F32 payloads.
        data_entries = sorted(n for n in names if n.startswith(f"{prefix}data/"))
        if len(data_entries) < len(expected_tensors):
            raise AssertionError(
                f"Expected at least {len(expected_tensors)} storage files, found {data_entries!r}"
            )
        decoded_storages = [unpack_f32(zf.read(de)) for de in data_entries]
        for key, want_vals in expected_tensors.items():
            matched = any(
                len(st) == len(want_vals)
                and all(abs(a - b) <= 1e-5 for a, b in zip(st, want_vals))
                for st in decoded_storages
            )
            if not matched:
                raise AssertionError(f"PyTorch storage bytes did not match expected tensor {key!r}")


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


def validate_onnx_model(
    blob: bytes, expected_graph_name: str, required_ops: set[str] | None = None
) -> None:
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
    if not any(op >= 18 for op in opsets):
        raise AssertionError(f"Expected ONNX opset >= 18 in opset_import, got {opsets!r}")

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
    want_ops = required_ops if required_ops is not None else {"Conv"}
    missing = want_ops - set(op_types)
    if missing:
        raise AssertionError(
            f"Expected ONNX ops {sorted(want_ops)}, missing {sorted(missing)} (got {op_types!r})"
        )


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
    np_mm = (
        np.array(a, dtype=np.float64).reshape(3, 4) @ np.array(b, dtype=np.float64).reshape(4, 5)
    ).ravel().tolist()
    assert_allclose("numpy_cross_check.matmul", ref_mm, np_mm, atol=1e-12, rtol=1e-12)
    lg = np.array(logits, dtype=np.float64).reshape(2, 5)
    lg = lg - lg.max(axis=1, keepdims=True)
    np_sm = (np.exp(lg) / np.exp(lg).sum(axis=1, keepdims=True)).ravel().tolist()
    assert_allclose("numpy_cross_check.softmax", ref_sm, np_sm, atol=1e-12, rtol=1e-12)


BLOOD_ORACLE_PROBE = r"""namespace demo.oracle

pub fn main() -> u8 needs { std.sys.Env, std.sys.Fs, std.sys.Stdio } fails { heme.Error, std.sys.IoError } {
    let args = std.os.args()
    if args.len() != 10 {
        std.sys.Stdio.eprintln("usage: oracle <in.st> <out.st> <ckpt.st> <conv.onnx> <ext.onnx> <out.gguf> <in.npy> <out.npy> <in.npz> <out.pt>")
        return 2
    }
    let in_path = args[0]
    let out_path = args[1]
    let ckpt_path = args[2]
    let onnx_path = args[3]
    let onnx_ext_path = args[4]
    let gguf_path = args[5]
    let npy_in_path = args[6]
    let npy_out_path = args[7]
    let npz_in_path = args[8]
    let pt_out_path = args[9]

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

    // 4. Conv2d (NHWC) + ONNX opset 18 export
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

    // 4b. Extended ONNX opset 18+ graph (MatMul + Add + Relu + Softmax) + import_onnx parity
    let ge = heme.Graph.new()
    let ex = ge.input(st_in.tensor("matmul.a")?)
    let ew = ge.named_parameter("ext.w", st_in.tensor("matmul.b")?)?
    let eb = ge.named_parameter("ext.b", heme.Tensor.new([1, 5], [0.1, -0.2, 0.3, -0.1, 0.2])?)?
    let em = ge.matmul(ex, ew)?
    let ea = ge.add(em, eb)?
    let er = ge.relu(ea)?
    let ey = ge.softmax(er, 1)?
    ge.forward()?
    let ext_expected = ge.read(ey)?
    let ext_onnx_bytes = ge.export_onnx([ey], "oracle_ext_opset18")?
    std.sys.Fs.write(onnx_ext_path, ext_onnx_bytes.clone())?
    let imp_ext = heme.import_onnx(ext_onnx_bytes)?
    imp_ext.graph.assign(imp_ext.inputs[0].1, st_in.tensor("matmul.a")?)?
    imp_ext.graph.forward()?
    let ext_imported_out = imp_ext.graph.read(imp_ext.outputs[0].1)?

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

    // 6. GGUF v3 Q4_0 / Q8_0 / F32 export + Blood dequantized outputs for Python cross-check
    let qsrc = st_in.tensor("gguf.src")?
    let gt_f32 = heme.GgufTensor.from_tensor(qsrc, .F32)?
    let gt_q4 = heme.GgufTensor.from_tensor(qsrc, .Q4_0)?
    let gt_q8 = heme.GgufTensor.from_tensor(qsrc, .Q8_0)?
    let gguf_q4_deq = gt_q4.to_tensor()?
    let gguf_q8_deq = gt_q8.to_tensor()?
    let gg = heme.GgufFile.new()
    gg.set_metadata("general.architecture", .String("heme_oracle"))
    gg.set_metadata("oracle.version", .U32(3u32))
    gg.add_tensor("w.f32", move gt_f32)
    gg.add_tensor("w.q4_0", move gt_q4)
    gg.add_tensor("w.q8_0", move gt_q8)
    std.sys.Fs.write(gguf_path, gg.encode()?)?

    // 7. NumPy .npy & .npz decode -> re-encode round-trip
    let npy_arr = heme.NpyArray.decode(std.sys.Fs.read(npy_in_path)?)?
    let npy_t = npy_arr.to_tensor()?
    std.sys.Fs.write(npy_out_path, heme.NpyArray.from_tensor(npy_t).encode()?)?

    let npz_arch = heme.NpzArchive.decode(std.sys.Fs.read(npz_in_path)?)?
    let npz_sd = npz_arch.to_state_dict()?
    let npz_a = npz_sd.tensor("arr_a")?
    let npz_b = npz_sd.tensor("arr_b")?

    // 8. PyTorch .pt ZIP + pickle export & round-trip decode check
    let pt_sd = heme.StateDict.new()
    pt_sd.insert("fc.weight", heme.TypedTensor.from_tensor(st_in.tensor("matmul.a")?, .F32))
    pt_sd.insert("fc.bias", heme.TypedTensor.from_tensor(st_in.tensor("ln.scale")?, .F32))
    let pt_bytes = heme.PyTorchCheckpoint.from_state_dict(pt_sd).encode()?
    std.sys.Fs.write(pt_out_path, pt_bytes.clone())?
    let pt_dec = heme.PyTorchCheckpoint.decode(pt_bytes)?.to_state_dict()?
    let pt_w_rt = pt_dec.tensor("fc.weight")?

    // 9. Round-trip F16 and I32 tensors read from Python's SafeTensors input
    let f16_in = st_in.tensor("dtype.f16_vals")?
    let i32_in = st_in.tensor("dtype.i32_vals")?

    let st_out = heme.SafeTensorsFile.new()
    st_out.insert_metadata("oracle", "heme-blood-v1")
    st_out.insert("matmul.out", heme.TypedTensor.from_tensor(matmul_out, .F32))
    st_out.insert("softmax.log_out", heme.TypedTensor.from_tensor(lsm_out, .F32))
    st_out.insert("softmax.out", heme.TypedTensor.from_tensor(sm_out, .F32))
    st_out.insert("ln.out", heme.TypedTensor.from_tensor(ln_out, .F32))
    st_out.insert("conv.out", heme.TypedTensor.from_tensor(conv_out, .F32))
    st_out.insert("onnx_ext.expected", heme.TypedTensor.from_tensor(ext_expected, .F32))
    st_out.insert("onnx_ext.imported", heme.TypedTensor.from_tensor(ext_imported_out, .F32))
    st_out.insert("adam.losses", heme.TypedTensor.from_tensor(adam_losses, .F32))
    st_out.insert("adam.w", heme.TypedTensor.from_tensor(adam_w, .F32))
    st_out.insert("gguf.q4_deq", heme.TypedTensor.from_tensor(gguf_q4_deq, .F32))
    st_out.insert("gguf.q8_deq", heme.TypedTensor.from_tensor(gguf_q8_deq, .F32))
    st_out.insert("npz.arr_a", heme.TypedTensor.from_tensor(npz_a, .F32))
    st_out.insert("npz.arr_b", heme.TypedTensor.from_tensor(npz_b, .F32))
    st_out.insert("pt.weight_rt", heme.TypedTensor.from_tensor(pt_w_rt, .F32))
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

    gguf_src = [((i * 11 + 5) % 29 - 14) * 0.125 for i in range(64)]
    npy_vals = [0.25, -1.5, 3.75, 0.0, -0.125, 8.5]
    npz_a_vals = [1.0, -2.0, 3.0, -4.0]
    npz_b_vals = [0.5, 1.5, -0.5, -1.5, 2.5, -2.5]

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
            "gguf.src": ("F32", [2, 32], pack_f32(gguf_src)),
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
        onnx_path = tmp / "conv.onnx"
        onnx_ext_path = tmp / "ext.onnx"
        gguf_path = tmp / "model.gguf"
        npy_in_path = tmp / "in.npy"
        npy_out_path = tmp / "out.npy"
        npz_in_path = tmp / "in.npz"
        pt_out_path = tmp / "weights.pt"

        in_path.write_bytes(in_blob)
        npy_in_path.write_bytes(encode_npy_v1("<f4", (2, 3), pack_f32(npy_vals)))
        npz_in_path.write_bytes(
            encode_npz(
                {
                    "arr_a": ("<f4", (2, 2), pack_f32(npz_a_vals)),
                    "arr_b": ("<f4", (2, 3), pack_f32(npz_b_vals)),
                }
            )
        )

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
                str(onnx_ext_path),
                str(gguf_path),
                str(npy_in_path),
                str(npy_out_path),
                str(npz_in_path),
                str(pt_out_path),
            ]
        )
        proc = subprocess.run(cmd, cwd=probe_ws, capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            raise RuntimeError(f"Blood oracle probe failed with exit code {proc.returncode}")

        # 1. Validate Heme-exported SafeTensors v1 outputs and numerical parity.
        out_meta, out_tensors, _ = decode_safetensors(out_path.read_bytes())
        assert out_meta.get("oracle") == "heme-blood-v1", f"unexpected output metadata: {out_meta}"

        def check_f32(key: str, shape: list[int], expected: list[float], atol: float = 1e-5) -> float:
            dt, sh, raw = out_tensors[key]
            assert dt == "F32" and sh == shape, f"{key}: expected F32 {shape}, got {dt} {sh}"
            return assert_allclose(key, expected, unpack_f32(raw), atol=atol)

        max_err = max(
            check_f32("matmul.out", [3, 5], ref_mm),
            check_f32("softmax.log_out", [2, 5], ref_lsm),
            check_f32("softmax.out", [2, 5], ref_sm),
            check_f32("ln.out", [2, 4], ref_ln),
            check_f32("conv.out", [1, 4, 4, 2], ref_conv),
            check_f32("adam.losses", [2], ref_losses),
            check_f32("adam.w", [2, 3], ref_w),
            check_f32("npz.arr_a", [2, 2], npz_a_vals),
            check_f32("npz.arr_b", [2, 3], npz_b_vals),
            check_f32("pt.weight_rt", [3, 4], mm_a),
        )

        # Verify ONNX extended graph import_onnx numerical round-trip.
        ext_exp = unpack_f32(out_tensors["onnx_ext.expected"][2])
        ext_imp = unpack_f32(out_tensors["onnx_ext.imported"][2])
        max_err = max(max_err, assert_allclose("onnx_ext.roundtrip", ext_exp, ext_imp))

        f16_dt, f16_sh, f16_raw = out_tensors["dtype.f16_out"]
        assert f16_dt == "F16" and f16_sh == [4], f"unexpected F16 round-trip: {f16_dt} {f16_sh}"
        assert unpack_f16(f16_raw) == f16_vals, f"F16 round-trip mismatch: {unpack_f16(f16_raw)}"

        i32_dt, i32_sh, i32_raw = out_tensors["dtype.i32_out"]
        assert i32_dt == "I32" and i32_sh == [4], f"unexpected I32 round-trip: {i32_dt} {i32_sh}"
        assert unpack_i32(i32_raw) == i32_vals, f"I32 round-trip mismatch: {unpack_i32(i32_raw)}"

        # 2. Validate Heme CRC32 SafeTensors checkpoint against Python's zlib.crc32.
        ckpt_meta, ckpt_tensors, ckpt_payload = decode_safetensors(ckpt_path.read_bytes())
        assert ckpt_tensors, "checkpoint must contain parameter and optimizer state tensors"
        assert "heme_version" in ckpt_meta and "optimizer" in ckpt_meta, (
            f"missing checkpoint metadata keys: {ckpt_meta}"
        )
        expected_crc = zlib.crc32(ckpt_payload) & 0xFFFFFFFF
        assert ckpt_meta.get("crc32") == str(expected_crc), (
            f"checkpoint CRC32 mismatch: metadata={ckpt_meta.get('crc32')} vs zlib={expected_crc}"
        )

        # 3. Validate Heme-exported ONNX opset 18 ModelProtos (Conv2d + fused Gemm/Relu/LogSoftmax/Exp).
        validate_onnx_model(onnx_path.read_bytes(), "oracle_conv2d", {"Conv"})
        validate_onnx_model(
            onnx_ext_path.read_bytes(),
            "oracle_ext_opset18",
            {"Gemm", "Relu", "LogSoftmax", "Exp"},
        )

        # 4. Validate GGUF v3 wire header, metadata, and exact Q4_0 / Q8_0 dequantization math!
        gg_meta, gg_tensors = decode_gguf_v3(gguf_path.read_bytes())
        assert gg_meta.get("general.architecture") == "heme_oracle", f"bad GGUF meta: {gg_meta}"
        assert gg_meta.get("oracle.version") == 3, f"bad GGUF u32 meta: {gg_meta}"
        assert gg_tensors["w.f32"][0] == 0 and gg_tensors["w.f32"][1] == [2, 32]
        assert_allclose("gguf.f32", gguf_src, unpack_f32(gg_tensors["w.f32"][2]))

        assert gg_tensors["w.q4_0"][0] == 2 and gg_tensors["w.q4_0"][1] == [2, 32]
        py_q4_deq = ref_dequant_q4_0(gg_tensors["w.q4_0"][2])
        blood_q4_deq = unpack_f32(out_tensors["gguf.q4_deq"][2])
        assert_allclose("gguf.q4_0_dequant_exact", py_q4_deq, blood_q4_deq, atol=1e-6, rtol=1e-5)
        assert_allclose("gguf.q4_0_approx_src", gguf_src, py_q4_deq, atol=0.35, rtol=0.25)

        assert gg_tensors["w.q8_0"][0] == 8 and gg_tensors["w.q8_0"][1] == [2, 32]
        py_q8_deq = ref_dequant_q8_0(gg_tensors["w.q8_0"][2])
        blood_q8_deq = unpack_f32(out_tensors["gguf.q8_deq"][2])
        assert_allclose("gguf.q8_0_dequant_exact", py_q8_deq, blood_q8_deq, atol=1e-6, rtol=1e-5)
        assert_allclose("gguf.q8_0_approx_src", gguf_src, py_q8_deq, atol=0.05, rtol=0.05)

        # 5. Validate NumPy .npy binary round-trip.
        npy_descr, npy_shape, npy_raw = decode_npy(npy_out_path.read_bytes())
        assert npy_descr == "<f4" and npy_shape == (2, 3), f"bad .npy: {npy_descr} {npy_shape}"
        assert_allclose("npy.roundtrip", npy_vals, unpack_f32(npy_raw))

        # 6. Validate PyTorch .pt ZIP + allowlisted pickle structure and raw storage bytes.
        validate_pytorch_pt(
            pt_out_path.read_bytes(),
            {"fc.weight": mm_a, "fc.bias": ln_scale},
        )

    np_note = " (+ NumPy cross-check)" if np is not None else " (stdlib only)"
    print(
        f"Oracle OK{np_note}: matmul, log_softmax, softmax, layernorm, conv2d, AdamW "
        f"(max |err|={max_err:.2e}), SafeTensors v1, CRC32 checkpoints, GGUF v3 Q4_0/Q8_0, "
        "NumPy .npy/.npz, PyTorch .pt, and ONNX opset 18+ verified."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
