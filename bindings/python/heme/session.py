"""High-level Device, Backend, Session, Stream, and Event wrappers for Heme ABI v4.1."""

from __future__ import annotations

import ctypes
import dataclasses
import os
from typing import Any, List, Optional, Sequence, Tuple

from ._ffi import (
    DeviceKind,
    DType,
    HemeDeviceInfo,
    HemeError,
    HemeMemoryStats,
    HemeSessionOptions,
    HemeSpec,
    MathMode,
    Status,
    check_status,
    load_heme_c_library,
)


@dataclasses.dataclass(frozen=True)
class Device:
    ordinal: int
    kind: DeviceKind
    name: str
    memory_bytes: int
    compute_major: int
    compute_minor: int


@dataclasses.dataclass(frozen=True)
class MemoryStats:
    total_slots: int
    dedicated_bytes: int
    pooled_arena_bytes: int
    peak_bytes: int
    saved_bytes: int


class Stream:
    """Asynchronous execution stream bound to a `Session`."""

    def __init__(self, session: "Session", handle: ctypes.c_void_p) -> None:
        self._session = session
        self._lib = session._lib
        self._handle: Optional[ctypes.c_void_p] = handle

    @property
    def handle(self) -> ctypes.c_void_p:
        if self._handle is None:
            raise HemeError(Status.INVALID, "stream is closed")
        return self._handle

    def sync(self) -> None:
        rc = self._lib.heme_c_stream_sync(self.handle)
        check_status(self._lib, rc, "stream_sync")

    def wait_event(self, event: "Event") -> None:
        rc = self._lib.heme_c_event_wait(self.handle, event.handle)
        check_status(self._lib, rc, "event_wait")

    def close(self) -> None:
        if self._handle is not None:
            self._lib.heme_c_stream_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "Stream":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Event:
    """Synchronization event bound to a `Session`."""

    def __init__(self, session: "Session", handle: ctypes.c_void_p) -> None:
        self._session = session
        self._lib = session._lib
        self._handle: Optional[ctypes.c_void_p] = handle

    @property
    def handle(self) -> ctypes.c_void_p:
        if self._handle is None:
            raise HemeError(Status.INVALID, "event is closed")
        return self._handle

    def record(self, stream: Stream) -> None:
        rc = self._lib.heme_c_event_record(self.handle, stream.handle)
        check_status(self._lib, rc, "event_record")

    def close(self) -> None:
        if self._handle is not None:
            self._lib.heme_c_event_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "Event":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Session:
    """Compiled computation-graph session on a Heme HAL device."""

    def __init__(
        self,
        backend: "Backend",
        device: int,
        capacity: int,
        handle: ctypes.c_void_p,
    ) -> None:
        self._backend = backend
        self._lib = backend._lib
        self.device = int(device)
        self.capacity = int(capacity)
        self._handle: Optional[ctypes.c_void_p] = handle
        self._slot_count = 0

    @property
    def handle(self) -> ctypes.c_void_p:
        if self._handle is None:
            raise HemeError(Status.INVALID, "session is closed")
        return self._handle

    def append(self, spec: HemeSpec, data: Optional[Sequence[float]] = None) -> int:
        if data is not None:
            arr = (ctypes.c_float * len(data))(*data)
            rc = self._lib.heme_c_session_append(self.handle, ctypes.byref(spec), arr, len(data))
        else:
            rc = self._lib.heme_c_session_append(self.handle, ctypes.byref(spec), None, 0)
        check_status(self._lib, rc, "session_append")
        slot = self._slot_count
        self._slot_count += 1
        return slot

    def append_typed(self, spec: HemeSpec, data: Optional[bytes | bytearray] = None) -> int:
        if data is not None:
            buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
            rc = self._lib.heme_c_session_append_typed(self.handle, ctypes.byref(spec), buf, len(data))
        else:
            rc = self._lib.heme_c_session_append_typed(self.handle, ctypes.byref(spec), None, 0)
        check_status(self._lib, rc, "session_append_typed")
        slot = self._slot_count
        self._slot_count += 1
        return slot

    def update(self, target: int, source: int) -> None:
        rc = self._lib.heme_c_session_update(self.handle, target, source)
        check_status(self._lib, rc, "session_update")

    def forward(self, count: Optional[int] = None) -> None:
        n = self._slot_count if count is None else int(count)
        rc = self._lib.heme_c_session_forward(self.handle, n)
        check_status(self._lib, rc, "session_forward")

    def forward_async(self, stream: Stream, count: Optional[int] = None) -> None:
        n = self._slot_count if count is None else int(count)
        rc = self._lib.heme_c_session_forward_async(self.handle, n, stream.handle)
        check_status(self._lib, rc, "session_forward_async")

    def train(self, objective: int) -> float:
        loss = ctypes.c_float(0.0)
        rc = self._lib.heme_c_session_train(self.handle, objective, ctypes.byref(loss))
        check_status(self._lib, rc, "session_train")
        return float(loss.value)

    def write(self, slot: int, values: Sequence[float]) -> None:
        arr = (ctypes.c_float * len(values))(*values)
        rc = self._lib.heme_c_session_write(self.handle, slot, arr, len(values))
        check_status(self._lib, rc, "session_write")

    def read(self, slot: int, count: int) -> List[float]:
        arr = (ctypes.c_float * count)()
        rc = self._lib.heme_c_session_read(self.handle, slot, arr, count)
        check_status(self._lib, rc, "session_read")
        return [float(arr[i]) for i in range(count)]

    def write_bytes(self, slot: int, data: bytes | bytearray) -> None:
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        rc = self._lib.heme_c_session_write_bytes(self.handle, slot, buf, len(data))
        check_status(self._lib, rc, "session_write_bytes")

    def read_bytes(self, slot: int, byte_len: int) -> bytes:
        buf = (ctypes.c_uint8 * byte_len)()
        rc = self._lib.heme_c_session_read_bytes(self.handle, slot, buf, byte_len)
        check_status(self._lib, rc, "session_read_bytes")
        return bytes(buf)

    def write_async(self, slot: int, data: bytes | bytearray, stream: Stream) -> None:
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        rc = self._lib.heme_c_session_write_async(self.handle, slot, buf, len(data), stream.handle)
        check_status(self._lib, rc, "session_write_async")

    def read_async(self, slot: int, byte_len: int, stream: Stream) -> bytearray:
        buf = (ctypes.c_uint8 * byte_len)()
        rc = self._lib.heme_c_session_read_async(self.handle, slot, buf, byte_len, stream.handle)
        check_status(self._lib, rc, "session_read_async")
        stream.sync()
        return bytearray(buf)

    def memory_stats(self) -> MemoryStats:
        raw = HemeMemoryStats()
        rc = self._lib.heme_c_session_memory_stats(self.handle, ctypes.byref(raw))
        check_status(self._lib, rc, "session_memory_stats")
        return MemoryStats(
            total_slots=int(raw.total_slots),
            dedicated_bytes=int(raw.dedicated_bytes),
            pooled_arena_bytes=int(raw.pooled_arena_bytes),
            peak_bytes=int(raw.peak_bytes),
            saved_bytes=int(raw.saved_bytes),
        )

    def profile(self, count: Optional[int] = None) -> Tuple[List[int], int]:
        n = self._slot_count if count is None else int(count)
        step_ns = (ctypes.c_uint64 * n)()
        total_ns = ctypes.c_uint64(0)
        rc = self._lib.heme_c_session_profile(self.handle, n, step_ns, ctypes.byref(total_ns))
        check_status(self._lib, rc, "session_profile")
        return [int(step_ns[i]) for i in range(n)], int(total_ns.value)

    def create_stream(self) -> Stream:
        handle = ctypes.c_void_p()
        rc = self._lib.heme_c_stream_create(self.handle, ctypes.byref(handle))
        check_status(self._lib, rc, "stream_create")
        return Stream(self, handle)

    def create_event(self) -> Event:
        handle = ctypes.c_void_p()
        rc = self._lib.heme_c_event_create(self.handle, ctypes.byref(handle))
        check_status(self._lib, rc, "event_create")
        return Event(self, handle)

    def close(self) -> None:
        if self._handle is not None:
            self._lib.heme_c_session_close(self._handle)
            self._handle = None

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Backend:
    """Dynamically loaded Heme ABI v4.1 HAL backend (`libheme_*.{so,dylib,dll}`)."""

    def __init__(
        self,
        library_path: str | os.PathLike[str],
        *,
        heme_c_path: Optional[str | os.PathLike[str]] = None,
    ) -> None:
        self._handle: Optional[ctypes.c_void_p] = None
        self._lib = load_heme_c_library(heme_c_path)
        self.library_path = str(library_path)
        handle = ctypes.c_void_p()
        rc = self._lib.heme_c_backend_load(self.library_path.encode("utf-8"), ctypes.byref(handle))
        check_status(self._lib, rc, f"backend_load({self.library_path})")
        self._handle = handle

    @classmethod
    def load(
        cls,
        library_path: str | os.PathLike[str],
        *,
        heme_c_path: Optional[str | os.PathLike[str]] = None,
    ) -> "Backend":
        return cls(library_path, heme_c_path=heme_c_path)

    @property
    def handle(self) -> ctypes.c_void_p:
        if self._handle is None:
            raise HemeError(Status.INVALID, "backend is unloaded")
        return self._handle

    def device_count(self) -> int:
        count = ctypes.c_int32(0)
        rc = self._lib.heme_c_device_count(self.handle, ctypes.byref(count))
        check_status(self._lib, rc, "device_count")
        return int(count.value)

    def device_info(self, device: int = 0) -> Device:
        info = HemeDeviceInfo()
        rc = self._lib.heme_c_device_info(self.handle, int(device), ctypes.byref(info))
        check_status(self._lib, rc, f"device_info({device})")
        kind = DeviceKind(info.kind) if info.kind in DeviceKind._value2member_map_ else DeviceKind.UNKNOWN
        return Device(
            ordinal=int(info.ordinal),
            kind=kind,
            name=info.name.decode("utf-8", errors="replace"),
            memory_bytes=int(info.memory_bytes),
            compute_major=int(info.compute_major),
            compute_minor=int(info.compute_minor),
        )

    def devices(self) -> List[Device]:
        return [self.device_info(i) for i in range(self.device_count())]

    def open_session(
        self,
        capacity: int,
        *,
        device: int = 0,
        math_mode: MathMode = MathMode.PEDANTIC_F32,
        enable_memory_pool: bool = True,
        storage_dtype: DType = DType.F32,
    ) -> Session:
        opts = HemeSessionOptions(
            math_mode=int(math_mode),
            enable_buffer_pool=1 if enable_memory_pool else 0,
            storage_dtype=int(storage_dtype),
        )
        handle = ctypes.c_void_p()
        rc = self._lib.heme_c_session_open(
            self.handle,
            int(device),
            int(capacity),
            ctypes.byref(opts),
            ctypes.byref(handle),
        )
        check_status(self._lib, rc, "session_open")
        return Session(self, device, capacity, handle)

    def close(self) -> None:
        if self._handle is not None:
            self._lib.heme_c_backend_unload(self._handle)
            self._handle = None

    def __enter__(self) -> "Backend":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
