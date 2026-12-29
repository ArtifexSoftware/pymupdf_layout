"""MuRuntime session dispatch. The host keeps verified model packs alive."""

import ctypes as ct
from functools import cache
import os
import weakref

from muruntime import Tensor, library, packaged
from .cpu_library import engine


def selected():
    mode = os.environ.get("PYMUPDF_LAYOUT_NATIVE_RUNTIME")
    if mode is None:
        # Use the installed MuRuntime library when present. Keep legacy C builds working.
        return packaged().is_file()
    if mode not in ("c", "rust"):
        raise ValueError("PYMUPDF_LAYOUT_NATIVE_RUNTIME must be c or rust")
    return mode == "rust"


def _check(rc, operation):
    if rc != 0:
        raise RuntimeError(f"MuRuntime {operation} failed with status {rc}")


@cache
def _page_abi(lib):
    if not hasattr(lib, "mr_v1_doc_abi"):
        return None
    lib.mr_v1_doc_abi.argtypes = []
    lib.mr_v1_doc_abi.restype = ct.c_uint32
    if lib.mr_v1_doc_abi() != 1:
        raise RuntimeError("Unsupported ViGraph page ABI")
    return lib


def page_library():
    """Older libraries without the page ABI use the legacy C engine."""
    return _page_abi(library()) if selected() else None


def builtin_abi(lib, role, plan):
    fn = getattr(lib, f"mr_v1_{role}_abi")
    fn.argtypes = [ct.c_uint32]
    fn.restype = ct.c_char_p
    raw = fn(plan)
    if not raw:
        raise RuntimeError(f"No built-in plan for {role} {plan}")
    return raw.decode("ascii")


class RustSession:
    def __init__(self, plan, pack, threads, mode):
        self.lib = library()
        self.ctx = ct.c_void_p()
        self.pack = pack
        self.plan = plan
        self.calls = 0
        weights = pack._weights
        self.builtin_ocr = plan in (5, 6) and hasattr(self.lib, "mr_v1_ocr_abi")
        self.builtin_stage1 = plan in (0, 3) and hasattr(self.lib, "mr_v1_stage1_abi")
        self.builtin_stage2 = plan in (1, 4) and hasattr(self.lib, "mr_v1_stage2_abi")
        self.builtin_table = plan == 2 and hasattr(self.lib, "mr_v1_table_abi")
        builtin = (
            self.builtin_ocr
            or self.builtin_stage1
            or self.builtin_stage2
            or self.builtin_table
        )
        _check(
            self.lib.mr_v1_session_create(
                None if builtin else str(engine()._name).encode("utf8"),
                plan,
                pack.abi.encode("ascii"),
                weights.ctypes.data,
                weights.nbytes,
                threads,
                mode,
                ct.byref(self.ctx),
            ),
            "create",
        )
        weakref.finalize(self, self._close, self.lib, self.ctx, pack)

    @staticmethod
    def _close(lib, ctx, pack):
        # Keep both the library and borrowed weights live through destruction.
        _check(lib.mr_v1_session_destroy(ctx), "destroy")

    def graph(self, tag, inputs, result, dst):
        target = result if dst is None else dst
        status = self.lib.mr_v1_run(self.ctx, inputs, len(inputs), target, len(target))
        if status != (1 if dst is None else 0):
            raise RuntimeError(f"{tag} failed with MuRuntime status {status}")
        self.calls += 1

    def release(self):
        _check(self.lib.mr_v1_result_release(self.ctx), "release")

    def ocr(self, image, result):
        x = Tensor()
        x.ptr = image.ctypes.data_as(ct.POINTER(ct.c_float))
        x.rank = image.ndim
        x.dims[: x.rank] = image.shape
        x.n = image.size
        out = Tensor()
        out.ptr = result.ctypes.data_as(ct.POINTER(ct.c_float))
        out.n = result.size
        _check(self.lib.mr_v1_run(self.ctx, ct.byref(x), 1, ct.byref(out), 1), "OCR")
        self.calls += 1
