"""Low-level ctypes FFI layer over `libheme_c.{so,dylib,dll}` (Heme ABI v4.1)."""

from __future__ import annotations

import ctypes
import enum
import os
import pathlib
import platform
from typing import Optional


HEME_ABI = 4
HEME_RANK = 16
HEME_IPC_HANDLE_SIZE = 64


class Status(enum.IntEnum):
    OK = 0
    LOAD = -1
    INCOMPATIBLE = -2
    DEVICE = -3
    ALLOC = -4
    INVALID = -5
    NONFINITE = -6
    BLAS = -7
    UNSUPPORTED = -8
    RUNTIME = -9


class DType(enum.IntEnum):
    F32 = 0
    F16 = 1
    BF16 = 2
    F8_E4M3 = 3
    F8_E5M2 = 4
    I32 = 5
    I64 = 6
    I8 = 7
    U8 = 8
    BOOL = 9
    Q4_NF4 = 10
    Q4_0 = 11
    Q8_0 = 12
    F64 = 13
    I16 = 14
    U16 = 15
    U32 = 16
    U64 = 17


class MathMode(enum.IntEnum):
    PEDANTIC_F32 = 0
    FAST_TF32 = 1
    MIXED_F16 = 2
    MIXED_BF16 = 3
    MIXED_FP8_E4M3 = 4
    MIXED_FP8_E5M2 = 5


class DeviceKind(enum.IntEnum):
    UNKNOWN = 0
    CUDA = 1
    ROCM = 2
    METAL = 3
    VULKAN = 4
    REFERENCE = 5
    WEBGPU = 6
    OPENCL = 7
    CPU = 8


class ReduceOp(enum.IntEnum):
    SUM = 0
    MEAN = 1
    MAX = 2
    MIN = 3


class Op(enum.IntEnum):
    LEAF = 0
    COPY = 1
    GATHER = 2
    UNFOLD = 3
    FOLD = 4
    SLICE = 5
    CONCAT = 6
    PAD = 7
    SELECT = 8
    RAND_UNIFORM = 9
    NEG = 10
    SQUARE = 11
    SQRT = 12
    EXP = 13
    LOG = 14
    TANH = 15
    SIGMOID = 16
    SOFTPLUS = 17
    RELU = 18
    POSITIVE = 19
    ADD = 20
    SUB = 21
    MUL = 22
    DIV = 23
    SUM = 30
    MEAN = 31
    LOG_SOFTMAX = 32
    MATMUL = 33
    ABS = 40
    SIGN = 41
    SIN = 42
    COS = 43
    ERF = 44
    RSQRT = 45
    FLOOR = 46
    CEIL = 47
    ROUND = 48
    SILU = 49
    GELU = 50
    POW = 60
    MIN = 61
    MAX = 62
    EQ = 63
    NE = 64
    LT = 65
    LE = 66
    GT = 67
    GE = 68
    REDUCE_MAX = 70
    REDUCE_MIN = 71
    REDUCE_PROD = 72
    ARGMAX = 73
    ARGMIN = 74
    GATHER_AXIS = 80
    SCATTER_ADD = 81
    INDEX_SELECT = 82
    INDEX_ADD = 83
    TOPK_INDICES = 84
    CAST = 90
    QMATMUL = 91
    CONV3D = 92
    GROUPED_GEMM = 93
    PAGED_ATTN = 94
    CUSTOM = 95
    FLASH_ATTN_VARLEN = 96


class HemeError(RuntimeError):
    """Exception raised when a Heme C ABI call returns a non-zero status code."""

    def __init__(self, status: int, message: str = "") -> None:
        self.status = int(status)
        if not message:
            message = f"Heme error status {self.status}"
        super().__init__(f"{message} (status={self.status})")


class HemeSpec(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint64),
        ("a", ctypes.c_uint64),
        ("b", ctypes.c_uint64),
        ("c", ctypes.c_uint64),
        ("count", ctypes.c_uint64),
        ("rows", ctypes.c_uint64),
        ("cols", ctypes.c_uint64),
        ("inner", ctypes.c_uint64),
        ("rank", ctypes.c_uint64),
        ("flags", ctypes.c_uint64),
        ("dims", ctypes.c_uint64 * HEME_RANK),
        ("left", ctypes.c_uint64 * HEME_RANK),
        ("right", ctypes.c_uint64 * HEME_RANK),
        ("dtype", ctypes.c_uint64),
    ]


class HemeDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("ordinal", ctypes.c_int32),
        ("kind", ctypes.c_uint32),
        ("memory_bytes", ctypes.c_uint64),
        ("compute_major", ctypes.c_uint32),
        ("compute_minor", ctypes.c_uint32),
        ("name", ctypes.c_char * 128),
    ]


class HemeSessionOptions(ctypes.Structure):
    _fields_ = [
        ("math_mode", ctypes.c_uint32),
        ("enable_buffer_pool", ctypes.c_uint32),
        ("storage_dtype", ctypes.c_uint32),
    ]


class HemeMemoryStats(ctypes.Structure):
    _fields_ = [
        ("total_slots", ctypes.c_uint64),
        ("dedicated_bytes", ctypes.c_uint64),
        ("pooled_arena_bytes", ctypes.c_uint64),
        ("peak_bytes", ctypes.c_uint64),
        ("saved_bytes", ctypes.c_uint64),
    ]


_CACHED_LIB: Optional[ctypes.CDLL] = None


def _default_lib_names() -> list[str]:
    sys_name = platform.system()
    if sys_name == "Darwin":
        # CMake builds a .dylib; `make c-bindings` builds a .so on every platform.
        return ["libheme_c.dylib", "libheme_c.so"]
    if sys_name == "Windows":
        return ["heme_c.dll", "libheme_c.dll"]
    return ["libheme_c.so"]


def _configure_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_int32 = ctypes.c_int32
    c_uint32 = ctypes.c_uint32
    c_uint64 = ctypes.c_uint64
    c_size_t = ctypes.c_size_t
    c_char_p = ctypes.c_char_p
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    p_void = ctypes.POINTER(c_void_p)
    p_opts = ctypes.POINTER(HemeSessionOptions)
    p_spec = ctypes.POINTER(HemeSpec)

    sigs = (
        ("heme_c_abi_version", [], c_uint32),
        ("heme_c_status_string", [c_int], c_char_p),
        ("heme_c_dtype_size", [c_uint32], c_size_t),
        ("heme_c_dtype_is_block", [c_uint32], c_int),
        ("heme_c_byte_size_for", [c_uint32, c_uint64, ctypes.POINTER(c_size_t)], c_int),
        ("heme_c_backend_load", [c_char_p, p_void], c_int),
        ("heme_c_backend_unload", [c_void_p], None),
        ("heme_c_device_count", [c_void_p, ctypes.POINTER(c_int32)], c_int),
        ("heme_c_device_info", [c_void_p, c_int32, ctypes.POINTER(HemeDeviceInfo)], c_int),
        ("heme_c_session_open", [c_void_p, c_int32, c_size_t, p_opts, p_void], c_int),
        ("heme_c_session_close", [c_void_p], None),
        ("heme_c_session_set_options", [c_void_p, p_opts], c_int),
        ("heme_c_session_append", [c_void_p, p_spec, c_float_p, c_size_t], c_int),
        ("heme_c_session_append_typed", [c_void_p, p_spec, c_u8_p, c_size_t], c_int),
        ("heme_c_session_update", [c_void_p, c_uint64, c_uint64], c_int),
        ("heme_c_session_forward", [c_void_p, c_uint64], c_int),
        ("heme_c_session_train", [c_void_p, c_uint64, c_float_p], c_int),
        ("heme_c_session_write", [c_void_p, c_uint64, c_float_p, c_size_t], c_int),
        ("heme_c_session_read", [c_void_p, c_uint64, c_float_p, c_size_t], c_int),
        ("heme_c_session_write_bytes", [c_void_p, c_uint64, c_u8_p, c_size_t], c_int),
        ("heme_c_session_read_bytes", [c_void_p, c_uint64, c_u8_p, c_size_t], c_int),
        ("heme_c_session_memory_stats", [c_void_p, ctypes.POINTER(HemeMemoryStats)], c_int),
        ("heme_c_session_profile", [c_void_p, c_uint64, c_u64_p, c_u64_p], c_int),
        ("heme_c_session_slot_copy_d2d", [c_void_p, c_uint64, c_void_p, c_uint64], c_int),
        ("heme_c_session_slot_alias_buf", [c_void_p, c_uint64, c_void_p], c_int),
        ("heme_c_stream_create", [c_void_p, p_void], c_int),
        ("heme_c_stream_destroy", [c_void_p], None),
        ("heme_c_stream_sync", [c_void_p], c_int),
        ("heme_c_event_create", [c_void_p, p_void], c_int),
        ("heme_c_event_destroy", [c_void_p], None),
        ("heme_c_event_record", [c_void_p, c_void_p], c_int),
        ("heme_c_event_wait", [c_void_p, c_void_p], c_int),
        ("heme_c_session_forward_async", [c_void_p, c_uint64, c_void_p], c_int),
        ("heme_c_session_write_async", [c_void_p, c_uint64, c_u8_p, c_size_t, c_void_p], c_int),
        ("heme_c_session_read_async", [c_void_p, c_uint64, c_u8_p, c_size_t, c_void_p], c_int),
        ("heme_c_buffer_alloc", [c_void_p, c_int32, c_uint64, c_uint32, p_void], c_int),
        ("heme_c_buffer_free", [c_void_p], None),
        ("heme_c_buffer_info", [c_void_p, ctypes.POINTER(c_int32), c_u64_p, ctypes.POINTER(c_uint32)], c_int),
        ("heme_c_buffer_write", [c_void_p, c_u8_p, c_size_t], c_int),
        ("heme_c_buffer_read", [c_void_p, c_u8_p, c_size_t], c_int),
        ("heme_c_buffer_copy_d2d", [c_void_p, c_uint64, c_void_p, c_uint64, c_size_t], c_int),
        ("heme_c_exec_eager_op", [c_void_p, c_int32, p_spec, p_void, c_size_t, c_void_p, c_uint32], c_int),
        ("heme_c_host_alloc_pinned", [c_void_p, c_int32, c_size_t, p_void], c_int),
        ("heme_c_host_free_pinned", [c_void_p, c_void_p], c_int),
        ("heme_c_buffer_to_dlpack", [c_void_p, c_i64_p, c_int32, p_void], c_int),
        ("heme_c_buffer_from_dlpack", [c_void_p, c_int32, c_void_p, p_void, c_u64_p, ctypes.POINTER(c_uint32)], c_int),
        ("heme_c_dlpack_delete", [c_void_p], None),
        ("heme_c_ipc_export", [c_void_p, c_u8_p, ctypes.POINTER(c_size_t)], c_int),
        ("heme_c_ipc_import", [c_void_p, c_int32, c_u8_p, c_size_t, c_uint64, c_uint32, p_void], c_int),
    )
    for name, argtypes, restype in sigs:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype

    return lib


def _default_candidates() -> list[str]:
    """Paths tried in order when no library is named; bare names use the system search path last."""
    candidates: list[str] = []
    env_path = os.environ.get("HEME_C_LIB")
    if env_path:
        candidates.append(env_path)
    pkg_dir = pathlib.Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent.parent
    names = _default_lib_names()
    for directory in (pkg_dir, repo_root / "build", pathlib.Path.cwd() / "build"):
        candidates.extend(str(directory / name) for name in names)
    candidates.extend(names)
    return candidates


def load_heme_c_library(path: Optional[str | os.PathLike[str]] = None) -> ctypes.CDLL:
    """Loads and configures `libheme_c.{so,dylib,dll}`."""
    global _CACHED_LIB
    if path is None and _CACHED_LIB is not None:
        return _CACHED_LIB

    candidates = [str(path)] if path is not None else _default_candidates()

    last_err: Optional[OSError] = None
    for cand in candidates:
        try:
            lib = _configure_lib(ctypes.CDLL(cand))
            if path is None:
                _CACHED_LIB = lib
            return lib
        except OSError as exc:
            last_err = exc

    raise HemeError(
        Status.LOAD,
        f"could not load libheme_c (tried {', '.join(candidates)}; build via `make c-bindings`): {last_err}",
    )


def check_status(lib: ctypes.CDLL, rc: int, context: str = "") -> None:
    if rc == Status.OK:
        return
    raw = lib.heme_c_status_string(rc)
    msg = raw.decode("utf-8", errors="replace") if raw else f"error {rc}"
    if context:
        msg = f"{context}: {msg}"
    raise HemeError(rc, msg)


def abi_version(lib_path: Optional[str | os.PathLike[str]] = None) -> int:
    lib = load_heme_c_library(lib_path)
    return int(lib.heme_c_abi_version())
