"""Persistent device Tensor with NumPy interop, DLPack v1.0 protocol, and eager HAL ops."""

from __future__ import annotations

import ctypes
import math
import struct
from typing import Any, List, Optional, Sequence, Tuple

from ._ffi import (
    HEME_IPC_HANDLE_SIZE,
    DType,
    HemeError,
    HemeSpec,
    MathMode,
    Op,
    Status,
    check_status,
)
from .dlpack import (
    DLDeviceType,
    consume_dlpack_capsule,
    dlpack_device_type_for_kind,
    wrap_dlpack_capsule,
)
from .session import Backend


_STRUCT_FMT: dict[DType, str] = {
    DType.F32: "f",
    DType.F64: "d",
    DType.I8: "b",
    DType.U8: "B",
    DType.I32: "i",
    DType.I64: "q",
    DType.BOOL: "?",
}

_NP_TYPESTR_TO_DTYPE: dict[str, DType] = {
    "<f4": DType.F32,
    "=f4": DType.F32,
    "<f8": DType.F64,
    "=f8": DType.F64,
    "<f2": DType.F16,
    "=f2": DType.F16,
    "|i1": DType.I8,
    "<i1": DType.I8,
    "|u1": DType.U8,
    "<u1": DType.U8,
    "<i4": DType.I32,
    "=i4": DType.I32,
    "<i8": DType.I64,
    "=i8": DType.I64,
    "|b1": DType.BOOL,
}

_DTYPE_TO_NP_NAME: dict[DType, str] = {
    DType.F32: "float32",
    DType.F64: "float64",
    DType.F16: "float16",
    DType.I8: "int8",
    DType.U8: "uint8",
    DType.I32: "int32",
    DType.I64: "int64",
    DType.BOOL: "bool",
}


def _prod(shape: Sequence[int]) -> int:
    total = 1
    for dim in shape:
        if dim <= 0:
            raise ValueError(f"tensor dimensions must be > 0, got {tuple(shape)}")
        total *= int(dim)
    return total


def _flatten_nested(values: Any) -> Tuple[Tuple[int, ...], List[Any]]:
    if isinstance(values, (list, tuple)):
        if len(values) == 0:
            raise ValueError("cannot infer tensor shape from empty sequence")
        if isinstance(values[0], (list, tuple)):
            sub_shape, flat = _flatten_nested(values[0])
            for row in values[1:]:
                rs, rf = _flatten_nested(row)
                if rs != sub_shape:
                    raise ValueError("ragged nested sequence")
                flat.extend(rf)
            return (len(values),) + sub_shape, flat
        return (len(values),), list(values)
    return (), [values]


def _unflatten(flat: Sequence[Any], shape: Tuple[int, ...]) -> Any:
    if len(shape) == 0:
        return flat[0]
    if len(shape) == 1:
        return list(flat)
    stride = _prod(shape[1:])
    return [
        _unflatten(flat[i * stride : (i + 1) * stride], shape[1:])
        for i in range(shape[0])
    ]


class Tensor:
    """Device-resident tensor backed by a persistent ABI v4.1 `HemeBuffer`."""

    def __init__(
        self,
        backend: Backend,
        handle: ctypes.c_void_p,
        shape: Tuple[int, ...],
        dtype: DType = DType.F32,
        device: int = 0,
    ) -> None:
        self._backend = backend
        self._lib = backend._lib
        self._handle: Optional[ctypes.c_void_p] = handle
        self._shape = tuple(int(d) for d in shape)
        self._dtype = DType(dtype)
        self._device = int(device)
        self._numel = _prod(self._shape) if self._shape else 1

    @property
    def handle(self) -> ctypes.c_void_p:
        if self._handle is None:
            raise HemeError(Status.INVALID, "tensor buffer has been freed")
        return self._handle

    @property
    def backend(self) -> Backend:
        return self._backend

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def numel(self) -> int:
        return self._numel

    @property
    def dtype(self) -> DType:
        return self._dtype

    @property
    def device(self) -> int:
        return self._device

    @property
    def nbytes(self) -> int:
        out = ctypes.c_size_t(0)
        rc = self._lib.heme_c_byte_size_for(int(self._dtype), self._numel, ctypes.byref(out))
        check_status(self._lib, rc, "byte_size_for")
        return int(out.value)

    @classmethod
    def zeros(
        cls,
        backend: Backend,
        shape: Sequence[int],
        dtype: DType = DType.F32,
        *,
        device: int = 0,
    ) -> "Tensor":
        tshape = tuple(int(d) for d in shape)
        count = _prod(tshape) if tshape else 1
        handle = ctypes.c_void_p()
        rc = backend._lib.heme_c_buffer_alloc(
            backend.handle, int(device), count, int(dtype), ctypes.byref(handle)
        )
        check_status(backend._lib, rc, "buffer_alloc")
        return cls(backend, handle, tshape, dtype, device)

    @classmethod
    def from_bytes(
        cls,
        backend: Backend,
        data: bytes | bytearray | memoryview,
        shape: Sequence[int],
        dtype: DType = DType.F32,
        *,
        device: int = 0,
    ) -> "Tensor":
        tensor = cls.zeros(backend, shape, dtype, device=device)
        raw = bytes(data)
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        rc = backend._lib.heme_c_buffer_write(tensor.handle, buf, len(raw))
        check_status(backend._lib, rc, "buffer_write")
        return tensor

    @classmethod
    def from_list(
        cls,
        backend: Backend,
        values: Sequence[Any],
        dtype: DType = DType.F32,
        *,
        device: int = 0,
    ) -> "Tensor":
        shape, flat = _flatten_nested(values)
        if dtype not in _STRUCT_FMT:
            raise ValueError(f"from_list supports scalar struct dtypes, got {dtype.name}")
        raw = struct.pack(f"<{len(flat)}{_STRUCT_FMT[dtype]}", *flat)
        return cls.from_bytes(backend, raw, shape, dtype, device=device)

    @classmethod
    def from_numpy(
        cls,
        backend: Backend,
        array: Any,
        *,
        device: int = 0,
    ) -> "Tensor":
        """Creates a `Tensor` from a NumPy `ndarray` or any `__array_interface__` buffer."""
        try:
            import numpy as np  # type: ignore[import-not-found]

            arr = np.ascontiguousarray(array)
            typestr = arr.dtype.str
            if typestr not in _NP_TYPESTR_TO_DTYPE:
                raise TypeError(f"unsupported NumPy dtype {arr.dtype!r}")
            return cls.from_bytes(
                backend,
                arr.tobytes(order="C"),
                tuple(int(d) for d in arr.shape),
                _NP_TYPESTR_TO_DTYPE[typestr],
                device=device,
            )
        except ImportError:
            pass

        if hasattr(array, "__array_interface__"):
            iface = array.__array_interface__
            typestr = str(iface["typestr"])
            if typestr not in _NP_TYPESTR_TO_DTYPE:
                raise TypeError(f"unsupported array typestr {typestr!r}")
            shape = tuple(int(d) for d in iface["shape"])
            strides = iface.get("strides")
            if strides is not None:
                itemsize = int(typestr[2:])
                expected = itemsize
                for dim, st in zip(reversed(shape), reversed(strides)):
                    if dim > 1 and st != expected:
                        raise ValueError("non-contiguous array requires NumPy to copy")
                    expected *= dim
            dtype = _NP_TYPESTR_TO_DTYPE[typestr]
            data_field = iface["data"]
            if isinstance(data_field, tuple):
                addr = int(data_field[0])
                nbytes = _prod(shape) * int(typestr[2:])
                raw = ctypes.string_at(addr, nbytes)
            else:
                raw = bytes(memoryview(data_field))
            return cls.from_bytes(backend, raw, shape, dtype, device=device)

        mv = memoryview(array)
        if not mv.c_contiguous:
            raise ValueError("buffer must be C-contiguous")
        fmt_map = {
            "f": DType.F32,
            "d": DType.F64,
            "b": DType.I8,
            "B": DType.U8,
            "i": DType.I32,
            "l": DType.I64 if mv.itemsize == 8 else DType.I32,
            "q": DType.I64,
            "?": DType.BOOL,
        }
        code = mv.format.lstrip("<>=")
        if code not in fmt_map:
            raise TypeError(f"unsupported memoryview format {mv.format!r}")
        return cls.from_bytes(backend, mv.tobytes(), tuple(mv.shape), fmt_map[code], device=device)

    def to_bytes(self) -> bytes:
        nb = self.nbytes
        buf = (ctypes.c_uint8 * nb)()
        rc = self._lib.heme_c_buffer_read(self.handle, buf, nb)
        check_status(self._lib, rc, "buffer_read")
        return bytes(buf)

    def to_memoryview(self) -> memoryview:
        raw = self.to_bytes()
        if self._dtype not in _STRUCT_FMT:
            return memoryview(raw)
        if self._shape:
            return memoryview(raw).cast(_STRUCT_FMT[self._dtype], shape=self._shape)
        return memoryview(raw).cast(_STRUCT_FMT[self._dtype])

    def to_list(self) -> Any:
        if self._dtype not in _STRUCT_FMT:
            raise ValueError(f"to_list requires scalar struct dtype, got {self._dtype.name}")
        raw = self.to_bytes()
        flat = struct.unpack(f"<{self._numel}{_STRUCT_FMT[self._dtype]}", raw)
        return _unflatten(flat, self._shape)

    def to_numpy(self) -> Any:
        """Copies tensor contents to a NumPy `ndarray` (requires `numpy`)."""
        import numpy as np  # type: ignore[import-not-found]

        if self._dtype not in _DTYPE_TO_NP_NAME:
            raise TypeError(f"dtype {self._dtype.name} has no native NumPy scalar dtype")
        arr = np.frombuffer(self.to_bytes(), dtype=np.dtype(_DTYPE_TO_NP_NAME[self._dtype]))
        return arr.reshape(self._shape).copy()

    def copy_from(self, src: "Tensor") -> None:
        if self.nbytes != src.nbytes:
            raise ValueError(f"byte length mismatch: {self.nbytes} vs {src.nbytes}")
        rc = self._lib.heme_c_buffer_copy_d2d(self.handle, 0, src.handle, 0, self.nbytes)
        check_status(self._lib, rc, "buffer_copy_d2d")

    # --- DLPack v1.0 Protocol ---

    def __dlpack_device__(self) -> Tuple[int, int]:
        dev_info = self._backend.device_info(self._device)
        return (int(dlpack_device_type_for_kind(dev_info.kind)), self._device)

    def __dlpack__(self, *, stream: Optional[int] = None) -> Any:
        _ = stream
        ndim = len(self._shape)
        c_shape = (ctypes.c_int64 * ndim)(*self._shape) if ndim > 0 else None
        out_ptr = ctypes.c_void_p()
        rc = self._lib.heme_c_buffer_to_dlpack(self.handle, c_shape, ndim, ctypes.byref(out_ptr))
        check_status(self._lib, rc, "buffer_to_dlpack")
        return wrap_dlpack_capsule(int(out_ptr.value or 0))

    @classmethod
    def from_dlpack(
        cls,
        backend: Backend,
        ext_tensor: Any,
        *,
        device: int = 0,
    ) -> "Tensor":
        """Imports a `Tensor` from any object implementing `__dlpack__` or a raw `'dltensor'` PyCapsule."""
        capsule = ext_tensor.__dlpack__() if hasattr(ext_tensor, "__dlpack__") else ext_tensor
        dl_ptr, shape = consume_dlpack_capsule(capsule)
        out_buf = ctypes.c_void_p()
        out_count = ctypes.c_uint64(0)
        out_dtype = ctypes.c_uint32(0)
        rc = backend._lib.heme_c_buffer_from_dlpack(
            backend.handle,
            int(device),
            ctypes.c_void_p(dl_ptr),
            ctypes.byref(out_buf),
            ctypes.byref(out_count),
            ctypes.byref(out_dtype),
        )
        if rc != Status.OK:
            backend._lib.heme_c_dlpack_delete(ctypes.c_void_p(dl_ptr))
            check_status(backend._lib, rc, "buffer_from_dlpack")
        return cls(backend, out_buf, shape, DType(int(out_dtype.value)), device)

    # --- IPC Handles ---

    def export_ipc(self) -> bytes:
        buf = (ctypes.c_uint8 * HEME_IPC_HANDLE_SIZE)()
        length = ctypes.c_size_t(HEME_IPC_HANDLE_SIZE)
        rc = self._lib.heme_c_ipc_export(self.handle, buf, ctypes.byref(length))
        check_status(self._lib, rc, "ipc_export")
        return bytes(buf[: int(length.value)])

    @classmethod
    def import_ipc(
        cls,
        backend: Backend,
        handle_bytes: bytes | bytearray,
        shape: Sequence[int],
        dtype: DType = DType.F32,
        *,
        device: int = 0,
    ) -> "Tensor":
        tshape = tuple(int(d) for d in shape)
        count = _prod(tshape) if tshape else 1
        buf = (ctypes.c_uint8 * len(handle_bytes)).from_buffer_copy(handle_bytes)
        out = ctypes.c_void_p()
        rc = backend._lib.heme_c_ipc_import(
            backend.handle, int(device), buf, len(handle_bytes), count, int(dtype), ctypes.byref(out)
        )
        check_status(backend._lib, rc, "ipc_import")
        return cls(backend, out, tshape, dtype, device)

    # --- Eager HAL Operations ---

    def _exec_unary(self, op: Op, out_dtype: Optional[DType] = None) -> "Tensor":
        dt = self._dtype if out_dtype is None else out_dtype
        out = Tensor.zeros(self._backend, self._shape, dt, device=self._device)
        spec = HemeSpec()
        spec.op = int(op)
        spec.a = 0
        spec.count = self._numel
        spec.dtype = int(dt)
        ins = (ctypes.c_void_p * 1)(self.handle)
        rc = self._lib.heme_c_exec_eager_op(
            self._backend.handle,
            self._device,
            ctypes.byref(spec),
            ins,
            1,
            out.handle,
            int(MathMode.PEDANTIC_F32),
        )
        check_status(self._lib, rc, f"exec_eager_op({op.name})")
        return out

    def _exec_binary(self, op: Op, other: "Tensor") -> "Tensor":
        if self._shape != other._shape:
            raise ValueError(f"shape mismatch for {op.name}: {self._shape} vs {other._shape}")
        if self._device != other._device:
            raise ValueError(f"device mismatch: {self._device} vs {other._device}")
        out = Tensor.zeros(self._backend, self._shape, self._dtype, device=self._device)
        spec = HemeSpec()
        spec.op = int(op)
        spec.a = 0
        spec.b = 1
        spec.count = self._numel
        spec.dtype = int(self._dtype)
        ins = (ctypes.c_void_p * 2)(self.handle, other.handle)
        rc = self._lib.heme_c_exec_eager_op(
            self._backend.handle,
            self._device,
            ctypes.byref(spec),
            ins,
            2,
            out.handle,
            int(MathMode.PEDANTIC_F32),
        )
        check_status(self._lib, rc, f"exec_eager_op({op.name})")
        return out

    def add(self, other: "Tensor") -> "Tensor":
        return self._exec_binary(Op.ADD, other)

    def sub(self, other: "Tensor") -> "Tensor":
        return self._exec_binary(Op.SUB, other)

    def mul(self, other: "Tensor") -> "Tensor":
        return self._exec_binary(Op.MUL, other)

    def div(self, other: "Tensor") -> "Tensor":
        return self._exec_binary(Op.DIV, other)

    def neg(self) -> "Tensor":
        return self._exec_unary(Op.NEG)

    def exp(self) -> "Tensor":
        return self._exec_unary(Op.EXP)

    def log(self) -> "Tensor":
        return self._exec_unary(Op.LOG)

    def relu(self) -> "Tensor":
        return self._exec_unary(Op.RELU)

    def tanh(self) -> "Tensor":
        return self._exec_unary(Op.TANH)

    def sigmoid(self) -> "Tensor":
        return self._exec_unary(Op.SIGMOID)

    def silu(self) -> "Tensor":
        return self._exec_unary(Op.SILU)

    def gelu(self) -> "Tensor":
        return self._exec_unary(Op.GELU)

    def cast(self, dtype: DType) -> "Tensor":
        return self._exec_unary(Op.CAST, out_dtype=dtype)

    def matmul(self, other: "Tensor") -> "Tensor":
        if self.ndim != 2 or other.ndim != 2:
            raise ValueError(f"matmul expects 2D tensors, got {self._shape} and {other._shape}")
        m, k1 = self._shape
        k2, n = other._shape
        if k1 != k2:
            raise ValueError(f"matmul inner dimension mismatch: {k1} != {k2}")
        out = Tensor.zeros(self._backend, (m, n), self._dtype, device=self._device)
        spec = HemeSpec()
        spec.op = int(Op.MATMUL)
        spec.a = 0
        spec.b = 1
        spec.rows = m
        spec.cols = n
        spec.inner = k1
        spec.count = m * n
        spec.dtype = int(self._dtype)
        ins = (ctypes.c_void_p * 2)(self.handle, other.handle)
        rc = self._lib.heme_c_exec_eager_op(
            self._backend.handle,
            self._device,
            ctypes.byref(spec),
            ins,
            2,
            out.handle,
            int(MathMode.PEDANTIC_F32),
        )
        check_status(self._lib, rc, "exec_eager_op(MATMUL)")
        return out

    def __add__(self, other: "Tensor") -> "Tensor":
        return self.add(other)

    def __sub__(self, other: "Tensor") -> "Tensor":
        return self.sub(other)

    def __mul__(self, other: "Tensor") -> "Tensor":
        return self.mul(other)

    def __truediv__(self, other: "Tensor") -> "Tensor":
        return self.div(other)

    def __neg__(self) -> "Tensor":
        return self.neg()

    def __matmul__(self, other: "Tensor") -> "Tensor":
        return self.matmul(other)

    def close(self) -> None:
        if self._handle is not None:
            self._lib.heme_c_buffer_free(self._handle)
            self._handle = None

    def __enter__(self) -> "Tensor":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Tensor(shape={self._shape}, dtype={self._dtype.name}, device={self._device})"


def from_numpy(backend: Backend, array: Any, *, device: int = 0) -> Tensor:
    return Tensor.from_numpy(backend, array, device=device)


def from_dlpack(backend: Backend, ext_tensor: Any, *, device: int = 0) -> Tensor:
    return Tensor.from_dlpack(backend, ext_tensor, device=device)


def _check_close(a: float, b: float, tol: float = 1e-5) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol
