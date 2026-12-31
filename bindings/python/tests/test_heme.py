"""Unit tests for the Python Heme ABI v4.1 bindings (NumPy, DLPack, Sessions, Eager ops, IPC)."""

from __future__ import annotations

import array
import gc
import os
import pathlib
import struct
import sys
import unittest
from unittest import mock

_THIS_DIR = pathlib.Path(__file__).resolve().parent
_PY_PKG_ROOT = _THIS_DIR.parent
_REPO_ROOT = _PY_PKG_ROOT.parent.parent
if str(_PY_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_PKG_ROOT))

import heme  # noqa: E402


def _find_reference_backend() -> str:
    env = os.environ.get("HEME_TEST_BACKEND")
    if env:
        return env
    for name in ("libheme_reference.so", "libheme_reference.dylib", "heme_reference.dll", "libheme_reference.dll"):
        cand = _REPO_ROOT / "build" / name
        if cand.exists():
            return str(cand)
    raise unittest.SkipTest("build/libheme_reference.{so,dylib,dll} not built; run `make reference c-bindings`")


class _MockNumpyArray:
    """Minimal __array_interface__ producer to verify NumPy protocol without requiring numpy installed."""

    def __init__(self, shape: tuple[int, ...], typestr: str, payload: bytes) -> None:
        self._buf = bytearray(payload)
        self.__array_interface__ = {
            "shape": shape,
            "typestr": typestr,
            "data": self._buf,
            "version": 3,
        }


class LibraryLookupTest(unittest.TestCase):
    def _candidates(self, system: str, env: dict[str, str]) -> list[str]:
        with mock.patch("platform.system", return_value=system), mock.patch.dict(os.environ, env):
            if "HEME_C_LIB" not in env:
                os.environ.pop("HEME_C_LIB", None)
            return heme._ffi._default_candidates()

    def test_finds_library_built_by_make_on_each_platform(self) -> None:
        built_by_make = str(_REPO_ROOT / "build" / "libheme_c.so")
        for system in ("Darwin", "Linux"):
            with self.subTest(system=system):
                found = self._candidates(system, {})
                self.assertIn(built_by_make, found)
                self.assertLess(found.index(built_by_make), found.index("libheme_c.so"))

    def test_env_override_is_tried_first(self) -> None:
        self.assertEqual(self._candidates("Darwin", {"HEME_C_LIB": "/x/custom.dylib"})[0], "/x/custom.dylib")


class HemePythonBindingsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.backend_path = _find_reference_backend()
        cls.backend = heme.Backend.load(cls.backend_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.backend.close()

    def test_abi_version_and_devices(self) -> None:
        self.assertEqual(heme.abi_version(), heme.HEME_ABI)
        count = self.backend.device_count()
        self.assertGreaterEqual(count, 1)
        devs = self.backend.devices()
        self.assertEqual(len(devs), count)
        self.assertEqual(devs[0].ordinal, 0)
        self.assertGreater(devs[0].memory_bytes, 0)
        self.assertTrue(len(devs[0].name) > 0)

        with self.assertRaises(heme.HemeError) as ctx:
            heme.Backend.load("/no/such/libheme_missing.so")
        self.assertEqual(ctx.exception.status, heme.Status.LOAD)

    def test_compiled_session_forward_profile_and_async_stream(self) -> None:
        with self.backend.open_session(capacity=3, device=0) as sess:
            leaf = heme.HemeSpec()
            leaf.op = int(heme.Op.LEAF)
            leaf.count = 4
            leaf.dtype = int(heme.DType.F32)

            s_a = sess.append(leaf, [1.0, 2.0, 3.0, 4.0])
            s_b = sess.append(leaf, [10.0, 20.0, 30.0, 40.0])

            add = heme.HemeSpec()
            add.op = int(heme.Op.ADD)
            add.a = s_a
            add.b = s_b
            add.count = 4
            add.dtype = int(heme.DType.F32)
            s_out = sess.append(add)

            sess.forward()
            out = sess.read(s_out, 4)
            for got, want in zip(out, [11.0, 22.0, 33.0, 44.0]):
                self.assertAlmostEqual(got, want, places=5)

            stats = sess.memory_stats()
            self.assertEqual(stats.total_slots, 3)
            self.assertGreater(stats.dedicated_bytes, 0)

            step_ns, total_ns = sess.profile()
            self.assertEqual(len(step_ns), 3)
            self.assertGreaterEqual(total_ns, 0)

            with sess.create_stream() as stream, sess.create_event() as event:
                raw_a2 = struct.pack("<4f", 2.0, 4.0, 6.0, 8.0)
                sess.write_async(s_a, raw_a2, stream)
                sess.forward_async(stream)
                event.record(stream)
                stream.wait_event(event)
                raw_out = sess.read_async(s_out, 16, stream)
                vals = struct.unpack("<4f", raw_out)
                for got, want in zip(vals, [12.0, 24.0, 36.0, 48.0]):
                    self.assertAlmostEqual(got, want, places=5)

    def test_tensor_eager_ops_and_cast(self) -> None:
        a = heme.Tensor.from_list(self.backend, [[1.0, 2.0], [3.0, 4.0]], heme.DType.F32)
        b = heme.Tensor.from_list(self.backend, [[2.0, 0.0], [1.0, 2.0]], heme.DType.F32)
        try:
            c_add = a + b
            self.assertEqual(c_add.shape, (2, 2))
            self.assertEqual(c_add.to_list(), [[3.0, 2.0], [4.0, 6.0]])

            c_sub = b - a
            self.assertEqual(c_sub.to_list(), [[1.0, -2.0], [-2.0, -2.0]])

            c_mul = a * b
            self.assertEqual(c_mul.to_list(), [[2.0, 0.0], [3.0, 8.0]])

            c_mm = a @ b
            # [[1,2],[3,4]] @ [[2,0],[1,2]] = [[4,4],[10,8]]
            self.assertEqual(c_mm.to_list(), [[4.0, 4.0], [10.0, 8.0]])

            neg_t = (-a).relu()
            self.assertEqual(neg_t.to_list(), [[0.0, 0.0], [0.0, 0.0]])

            # F32 -> F16 -> F32 round-trip via HE_CAST.
            as_f16 = a.cast(heme.DType.F16)
            self.assertEqual(as_f16.dtype, heme.DType.F16)
            self.assertEqual(as_f16.nbytes, 8)
            back_f32 = as_f16.cast(heme.DType.F32)
            self.assertEqual(back_f32.to_list(), [[1.0, 2.0], [3.0, 4.0]])

            # Device-to-device copy.
            dst = heme.Tensor.zeros(self.backend, (2, 2), heme.DType.F32)
            dst.copy_from(c_mm)
            self.assertEqual(dst.to_list(), [[4.0, 4.0], [10.0, 8.0]])
            for t in (c_add, c_sub, c_mul, c_mm, neg_t, as_f16, back_f32, dst):
                t.close()
        finally:
            a.close()
            b.close()

    def test_numpy_and_buffer_interop(self) -> None:
        # 1. Standard library array.array (PEP 3118 buffer protocol).
        arr_buf = array.array("f", [1.5, -2.5, 3.5, 4.5])
        t_buf = heme.from_numpy(self.backend, arr_buf)
        self.assertEqual(t_buf.shape, (4,))
        self.assertEqual(t_buf.dtype, heme.DType.F32)
        self.assertEqual(list(t_buf.to_memoryview()), [1.5, -2.5, 3.5, 4.5])
        t_buf.close()

        # 2. __array_interface__ producer (NumPy protocol even when numpy is absent).
        mock_arr = _MockNumpyArray((2, 3), "<f4", struct.pack("<6f", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
        t_iface = heme.from_numpy(self.backend, mock_arr)
        self.assertEqual(t_iface.shape, (2, 3))
        self.assertEqual(t_iface.to_list(), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        t_iface.close()

        # 3. Real NumPy interop whenever numpy is installed.
        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            return
        np_in = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        t_np = heme.from_numpy(self.backend, np_in)
        np_out = t_np.to_numpy()
        self.assertTrue(np.allclose(np_in, np_out))
        t_np.close()

    def test_dlpack_v1_round_trip_and_capsule_safety(self) -> None:
        src = heme.Tensor.from_list(self.backend, [[1.25, -2.5], [3.75, 8.0]], heme.DType.F32)
        try:
            dev_type, dev_id = src.__dlpack_device__()
            on_metal = self.backend.device_info(0).kind == heme.DeviceKind.METAL
            self.assertEqual(dev_type, int(heme.DLDeviceType.METAL if on_metal else heme.DLDeviceType.CPU))
            self.assertEqual(dev_id, 0)

            # Tensor -> DLPack -> Tensor round-trip.
            imported = heme.from_dlpack(self.backend, src)
            self.assertEqual(imported.shape, (2, 2))
            self.assertEqual(imported.dtype, heme.DType.F32)
            self.assertEqual(imported.to_list(), [[1.25, -2.5], [3.75, 8.0]])
            imported.close()

            # Double-consuming the same capsule must raise ValueError cleanly.
            cap = src.__dlpack__()
            imp2 = heme.from_dlpack(self.backend, cap)
            imp2.close()
            with self.assertRaises(ValueError):
                heme.from_dlpack(self.backend, cap)

            # Unconsumed capsule cleanly invokes its deleter on GC without crashing.
            unused_cap = src.__dlpack__()
            del unused_cap
            gc.collect()

            # External host CPU DLPack capsule -> Heme Tensor.
            raw = struct.pack("<3f", 9.0, -4.0, 2.5)
            ext_cap = heme.host_bytes_to_dlpack_capsule(raw, (3,), heme.DType.F32)
            from_ext = heme.from_dlpack(self.backend, ext_cap)
            self.assertEqual(from_ext.shape, (3,))
            self.assertEqual(from_ext.to_list(), [9.0, -4.0, 2.5])
            from_ext.close()
        finally:
            src.close()

    def test_ipc_export_import(self) -> None:
        src = heme.Tensor.from_list(self.backend, [7.0, 8.0, 9.0, 10.0], heme.DType.F32)
        try:
            handle = src.export_ipc()
            self.assertGreater(len(handle), 0)
            shared = heme.Tensor.import_ipc(self.backend, handle, (4,), heme.DType.F32)
            self.assertEqual(shared.to_list(), [7.0, 8.0, 9.0, 10.0])
            shared.close()
        finally:
            src.close()


if __name__ == "__main__":
    unittest.main()
