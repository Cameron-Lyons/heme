"""Python bindings for Heme ABI v4.1 native HAL backends."""

from ._ffi import (
    HEME_ABI,
    DeviceKind,
    DType,
    HemeError,
    HemeSpec,
    MathMode,
    Op,
    ReduceOp,
    Status,
    abi_version,
)
from .dlpack import DLDataTypeCode, DLDeviceType, host_bytes_to_dlpack_capsule
from .session import Backend, Device, Event, MemoryStats, Session, Stream
from .tensor import Tensor, from_dlpack, from_numpy

__version__ = "0.2.0"

__all__ = [
    "HEME_ABI",
    "__version__",
    "Backend",
    "Device",
    "DeviceKind",
    "DLDataTypeCode",
    "DLDeviceType",
    "DType",
    "Event",
    "HemeError",
    "HemeSpec",
    "MathMode",
    "MemoryStats",
    "Op",
    "ReduceOp",
    "Session",
    "Status",
    "Stream",
    "Tensor",
    "abi_version",
    "from_dlpack",
    "from_numpy",
    "host_bytes_to_dlpack_capsule",
]
