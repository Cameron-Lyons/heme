"""DLPack v1.0 C ABI structures and Python PyCapsule protocol helpers."""

from __future__ import annotations

import ctypes
import enum
from typing import Any, Tuple

from ._ffi import DeviceKind, DType, HemeError, Status

DLPACK_CAPSULE_NAME = b"dltensor"
DLPACK_USED_NAME = b"used_dltensor"


class DLDeviceType(enum.IntEnum):
    CPU = 1
    CUDA = 2
    CUDA_HOST = 3
    OPENCL = 4
    VULKAN = 7
    METAL = 8
    VPI = 9
    ROCM = 10
    ROCM_HOST = 11
    EXT_DEV = 12
    CUDA_MANAGED = 13
    ONEAPI = 14
    WEBGPU = 15


class DLDataTypeCode(enum.IntEnum):
    INT = 0
    UINT = 1
    FLOAT = 2
    OPAQUE_HANDLE = 3
    BFLOAT = 4
    COMPLEX = 5
    BOOL = 6
    FLOAT8_E4M3FN = 10
    FLOAT8_E5M2 = 12


class DLDevice(ctypes.Structure):
    _fields_ = [
        ("device_type", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
    ]


class DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class DLManagedTensor(ctypes.Structure):
    pass


_DELETER_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(DLManagedTensor))

DLManagedTensor._fields_ = [
    ("dl_tensor", DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DELETER_FN),
]

_CAPSULE_DESTRUCTOR = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

_pyapi = ctypes.pythonapi
_PyCapsule_New = _pyapi.PyCapsule_New
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, _CAPSULE_DESTRUCTOR]
_PyCapsule_New.restype = ctypes.py_object

_PyCapsule_IsValid = _pyapi.PyCapsule_IsValid
_PyCapsule_IsValid.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_IsValid.restype = ctypes.c_int

_PyCapsule_GetPointer = _pyapi.PyCapsule_GetPointer
_PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_GetPointer.restype = ctypes.c_void_p

_PyCapsule_SetName = _pyapi.PyCapsule_SetName
_PyCapsule_SetName.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_SetName.restype = ctypes.c_int

# Raw-pointer aliases used inside PyCapsule destructors (where ob_refcnt == 0).
_PyCapsule_IsValid_Raw = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p)(
    ("PyCapsule_IsValid", _pyapi)
)
_PyCapsule_GetPointer_Raw = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)(
    ("PyCapsule_GetPointer", _pyapi)
)


@_CAPSULE_DESTRUCTOR
def _dlpack_capsule_destructor(capsule_ptr: int) -> None:
    if capsule_ptr and _PyCapsule_IsValid_Raw(capsule_ptr, DLPACK_CAPSULE_NAME):
        ptr = _PyCapsule_GetPointer_Raw(capsule_ptr, DLPACK_CAPSULE_NAME)
        if ptr:
            mt_ptr = ctypes.cast(ptr, ctypes.POINTER(DLManagedTensor))
            if bool(mt_ptr.contents.deleter):
                mt_ptr.contents.deleter(mt_ptr)


def dlpack_device_type_for_kind(kind: DeviceKind) -> DLDeviceType:
    mapping = {
        DeviceKind.CPU: DLDeviceType.CPU,
        DeviceKind.REFERENCE: DLDeviceType.CPU,
        DeviceKind.CUDA: DLDeviceType.CUDA,
        DeviceKind.ROCM: DLDeviceType.ROCM,
        DeviceKind.METAL: DLDeviceType.METAL,
        DeviceKind.VULKAN: DLDeviceType.VULKAN,
        DeviceKind.OPENCL: DLDeviceType.OPENCL,
        DeviceKind.WEBGPU: DLDeviceType.WEBGPU,
    }
    return mapping.get(kind, DLDeviceType.CPU)


def dltype_from_heme(dtype: DType) -> DLDataType:
    table = {
        DType.F32: (DLDataTypeCode.FLOAT, 32),
        DType.F64: (DLDataTypeCode.FLOAT, 64),
        DType.F16: (DLDataTypeCode.FLOAT, 16),
        DType.BF16: (DLDataTypeCode.BFLOAT, 16),
        DType.F8_E4M3: (DLDataTypeCode.FLOAT8_E4M3FN, 8),
        DType.F8_E5M2: (DLDataTypeCode.FLOAT8_E5M2, 8),
        DType.I8: (DLDataTypeCode.INT, 8),
        DType.U8: (DLDataTypeCode.UINT, 8),
        DType.I32: (DLDataTypeCode.INT, 32),
        DType.I64: (DLDataTypeCode.INT, 64),
        DType.BOOL: (DLDataTypeCode.BOOL, 8),
    }
    if dtype not in table:
        raise HemeError(Status.UNSUPPORTED, f"dtype {dtype.name} is not representable in DLPack")
    code, bits = table[dtype]
    return DLDataType(code=int(code), bits=bits, lanes=1)


def wrap_dlpack_capsule(dl_managed_ptr: int) -> Any:
    """Wraps a `DLManagedTensor*` address into a standard `'dltensor'` PyCapsule."""
    if not dl_managed_ptr:
        raise HemeError(Status.INVALID, "null DLManagedTensor pointer")
    return _pyapi.PyCapsule_New(
        ctypes.c_void_p(dl_managed_ptr),
        DLPACK_CAPSULE_NAME,
        _dlpack_capsule_destructor,
    )


def consume_dlpack_capsule(capsule: Any) -> Tuple[int, Tuple[int, ...]]:
    """Consumes a `'dltensor'` PyCapsule, returning `(DLManagedTensor*, shape)` and renaming to `'used_dltensor'`."""
    if not _pyapi.PyCapsule_IsValid(capsule, DLPACK_CAPSULE_NAME):
        raise ValueError("expected an unconsumed 'dltensor' PyCapsule")
    ptr = _pyapi.PyCapsule_GetPointer(capsule, DLPACK_CAPSULE_NAME)
    if not ptr:
        raise ValueError("DLPack capsule contains null pointer")
    mt = ctypes.cast(ptr, ctypes.POINTER(DLManagedTensor)).contents
    ndim = int(mt.dl_tensor.ndim)
    shape = tuple(int(mt.dl_tensor.shape[i]) for i in range(ndim)) if ndim > 0 else ()
    if _pyapi.PyCapsule_SetName(capsule, DLPACK_USED_NAME) != 0:
        raise RuntimeError("failed to mark DLPack capsule as consumed")
    return int(ptr), shape


# Keep host-side DLPack exports alive until deleter runs.
_LIVE_HOST_DLPACK: dict[int, tuple[Any, Any, Any, Any]] = {}


@_DELETER_FN
def _host_dlpack_deleter(mt_ptr: Any) -> None:
    if mt_ptr:
        addr = ctypes.addressof(mt_ptr.contents)
        _LIVE_HOST_DLPACK.pop(addr, None)


def host_bytes_to_dlpack_capsule(
    raw: bytes | bytearray,
    shape: Tuple[int, ...],
    dtype: DType,
    device_id: int = 0,
) -> Any:
    """Creates a valid CPU `'dltensor'` PyCapsule owning a contiguous byte buffer."""
    buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
    ndim = len(shape)
    c_shape = (ctypes.c_int64 * ndim)(*shape) if ndim > 0 else None
    strides: list[int] = [0] * ndim
    st = 1
    for i in range(ndim - 1, -1, -1):
        strides[i] = st
        st *= shape[i]
    c_strides = (ctypes.c_int64 * ndim)(*strides) if ndim > 0 else None

    mt = DLManagedTensor()
    mt.dl_tensor.data = ctypes.cast(buf, ctypes.c_void_p)
    mt.dl_tensor.device = DLDevice(int(DLDeviceType.CPU), int(device_id))
    mt.dl_tensor.ndim = ndim
    mt.dl_tensor.dtype = dltype_from_heme(dtype)
    mt.dl_tensor.shape = ctypes.cast(c_shape, ctypes.POINTER(ctypes.c_int64)) if c_shape else None
    mt.dl_tensor.strides = ctypes.cast(c_strides, ctypes.POINTER(ctypes.c_int64)) if c_strides else None
    mt.dl_tensor.byte_offset = 0
    mt.manager_ctx = None
    mt.deleter = _host_dlpack_deleter

    addr = ctypes.addressof(mt)
    _LIVE_HOST_DLPACK[addr] = (mt, buf, c_shape, c_strides)
    return wrap_dlpack_capsule(addr)
