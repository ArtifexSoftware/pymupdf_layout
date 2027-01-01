"""MuInfer session dispatch. The host keeps verified model packs alive."""

import ctypes as ct
from functools import cache
import weakref

from muinfer import Tensor, library


def _check(rc, operation):
    if rc != 0:
        raise RuntimeError(f"MuInfer {operation} failed with status {rc}")


@cache
def _page_abi(lib):
    if not hasattr(lib, "mr_v1_doc_abi"):
        raise RuntimeError("MuInfer is missing the ViGraph page ABI")
    lib.mr_v1_doc_abi.argtypes = []
    lib.mr_v1_doc_abi.restype = ct.c_uint32
    if lib.mr_v1_doc_abi() != 1:
        raise RuntimeError("Unsupported ViGraph page ABI")
    return lib


def page_library():
    return _page_abi(library())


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
        _check(
            self.lib.mr_v1_session_create(
                None,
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
            raise RuntimeError(f"{tag} failed with MuInfer status {status}")
        self.calls += 1

    def release(self):
        _check(self.lib.mr_v1_result_release(self.ctx), "release")
