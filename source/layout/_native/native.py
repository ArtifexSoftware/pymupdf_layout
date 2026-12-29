"""ctypes bridge for compatible ViGraph model packs. No ORT imports here."""

import ctypes as ct
from functools import cache
from pathlib import Path
from types import SimpleNamespace
import weakref

import numpy as np
from .bridge import RustSession, Tensor, selected
from .cpu_library import BUILD, engine
from .bridge import builtin_abi, page_library
from .model_pack import ModelPack, ROLES


@cache
def _direct():
    LIB = engine()
    LIB.vg_create.argtypes = [ct.c_int, ct.c_void_p, ct.c_size_t, ct.c_int]
    LIB.vg_create.restype = ct.c_void_p
    LIB.vg_model_abi.argtypes = []
    LIB.vg_model_abi.restype = ct.c_char_p
    LIB.vg_create_checked.argtypes = [ct.c_char_p, *LIB.vg_create.argtypes]
    LIB.vg_create_checked.restype = ct.c_void_p
    LIB.vg_destroy.argtypes = [ct.c_void_p]
    LIB.vg_destroy.restype = None
    LIB.vg_run.argtypes = [ct.c_void_p, ct.POINTER(Tensor), ct.POINTER(Tensor)]
    LIB.vg_run.restype = ct.c_int
    LIB.vg_run_into.argtypes = [*LIB.vg_run.argtypes, ct.POINTER(Tensor)]
    LIB.vg_run_into.restype = ct.c_int
    LIB.vg_stage1_mode.argtypes = [ct.c_void_p, ct.c_int]
    LIB.vg_stage1_mode.restype = None
    LIB.vg_stage2_mode.argtypes = [ct.c_void_p, ct.c_int]
    LIB.vg_stage2_mode.restype = None
    LIB.vg_table_mode.argtypes = [ct.c_void_p, ct.c_int]
    LIB.vg_table_mode.restype = None
    return LIB


def __getattr__(name):
    if name == "LIB":
        return _direct()
    raise AttributeError(name)


def _abi(role, plan, symbol):
    rust = page_library()
    if rust is not None:
        return builtin_abi(rust, role, plan)
    fn = getattr(_direct(), symbol, None)
    if fn is None:
        raise RuntimeError(f"The legacy C engine has no {role} plan {plan}")
    fn.argtypes = []
    fn.restype = ct.c_char_p
    return fn().decode("ascii")


TABLE_MODES = {"original": 0, "fused": 1, "winograd": 2, "stream": 3}


ABI = _abi("stage1", 0, "vg_model_abi")
if not (BUILD / "default.mupack").is_file():
    raise RuntimeError("Missing ViGraph model pack default.mupack")
DEFAULT = ModelPack(
    BUILD / "default.mupack",
    ABI,
    "1badee626fc1407b23cdf038b31e49311f22976022bf5fcf3d95aecf788e6526",
)


@cache
def small_stage1():
    if not (BUILD / "small.mupack").is_file():
        raise RuntimeError("Missing ViGraph 0.2.4 Stage 1 model pack small.mupack")
    return ModelPack(
        BUILD / "small.mupack",
        _abi("stage1", 3, "vg_small_abi"),
        "5a81a296bcd5170514c4615b90abee54b3ff7f6aac565a5f0d44796572dd9639",
    )


@cache
def small_stage2():
    if not (BUILD / "sgc.mupack").is_file():
        raise RuntimeError("Missing ViGraph 0.2.4 Stage 2 model pack sgc.mupack")
    return ModelPack(
        BUILD / "sgc.mupack",
        _abi("stage2", 4, "vg_sgc_abi"),
        "6270236686d3d16b702df72ea68e34c37cec83e7a1430a5a687a36b68c69a55a",
    )


def load_pack(path, *, sha256=None, small=False, sgc=False):
    reference = small_stage2() if sgc else small_stage1() if small else DEFAULT
    pack = ModelPack(path, reference.abi, sha256)
    # Loading a published copy of the reference pack must not retain a second
    # set of the same weights in every worker.
    if pack.sha256 == reference.sha256:
        return reference
    return pack


class Session:
    """One instance per model. Inputs must be from the matching ViGraph pipeline."""

    def __init__(
        self,
        path,
        threads,
        *,
        optimized=True,
        table_mode="winograd",
        gnn=True,
        pack=DEFAULT,
    ):
        if table_mode not in TABLE_MODES:
            raise ValueError(f"Unknown table mode {table_mode}")
        self.pack = pack
        spec = pack.specs[Path(path).stem]
        self.tag = ROLES[spec["id"]]
        self.metadata = spec.get("metadata", {})
        self.inputs = [SimpleNamespace(**i) for i in spec["inputs"]]
        self.outputs = [SimpleNamespace(name=n) for n in spec["outputs"]]
        self.names = spec["outputs"]
        self.fast = self.tag == "stage1" and optimized
        self.shapes = None
        self.rust = None
        if (
            table_mode == "stream"
            and page_library() is None
            and not hasattr(_direct(), "vg_table_streaming")
        ):
            table_mode = "winograd"
        if selected():
            plan = spec["id"] + (3 if pack.abi != ABI else 0)
            mode = (int(self.fast), int(gnn), TABLE_MODES[table_mode])[spec["id"]]
            self.rust = RustSession(plan, pack, threads, mode)
            return
        LIB = self._engine = _direct()
        self.ctx = LIB.vg_create_checked(
            pack.abi.encode("ascii"),
            spec["id"],
            pack._weights.ctypes.data,
            pack._weights.nbytes,
            threads,
        )
        if not self.ctx:
            raise RuntimeError("Invalid engine or weights")
        weakref.finalize(self, LIB.vg_destroy, self.ctx)
        LIB.vg_stage1_mode(self.ctx, int(self.fast))
        LIB.vg_stage2_mode(self.ctx, int(gnn))
        LIB.vg_table_mode(self.ctx, TABLE_MODES[table_mode])

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map=dict(self.metadata))

    def run(self, names, feed):
        arrays = []
        dims = {}
        args = (Tensor * len(self.inputs))()
        for desc, slot in zip(self.inputs, args):
            if self.metadata.get("cnn4gnn.half_edges") == "1" and desc.name in (
                "edge_index",
                "node_nbr",
            ):
                # The pinned model exposes INT64 indices. Validate before
                # packing them into the executor's exact FP32 integer range.
                indices = np.asarray(feed[desc.name])
                if indices.dtype != np.int64:
                    raise ValueError(f"Expected int64 {desc.name}")
                if indices.size and (
                    indices.min() < (-1 if desc.name == "node_nbr" else 0)
                    or indices.max() >= dims["num_nodes"]
                ):
                    raise ValueError(f"Out-of-range {desc.name}")
            arr = np.ascontiguousarray(feed[desc.name], dtype=np.float32)
            if arr.ndim != len(desc.shape):
                raise ValueError(desc.name)
            for actual, required in zip(arr.shape, desc.shape):
                size = (
                    required
                    if isinstance(required, int)
                    else dims.setdefault(required, actual)
                )
                if (
                    actual != size
                    or actual > 1000000
                    or (not actual and required not in ("E", "num_edges"))
                ):
                    raise ValueError((desc.name, arr.shape, desc.shape))
            arrays.append(arr)
            slot.ptr = arr.ctypes.data_as(ct.POINTER(ct.c_float))
            slot.rank = arr.ndim
            slot.dims[: arr.ndim] = arr.shape
            slot.n = arr.size
        if self.metadata.get("cnn4gnn.half_edges") == "1":
            if dims["num_edges"] % 2:
                raise ValueError("Expected forward and reverse edges")
        elif dims.get("N", dims.get("num_nodes", 0)) > 46340:
            raise ValueError("Graph exceeds signed 32-bit pair index range")
        result = (Tensor * len(self.outputs))()
        # Learn fixed shapes on the first call. Subsequent calls can write
        # directly into owned NumPy storage without borrowing engine memory.
        values = {}
        dst = None
        if self.shapes is not None:
            dst = (Tensor * len(self.outputs))()
            for key, shape, slot in zip(self.names, self.shapes, dst):
                a = values[key] = np.empty(shape, np.float32)
                slot.ptr = a.ctypes.data_as(ct.POINTER(ct.c_float))
                slot.n = a.size
        if self.rust is None:
            status = self._engine.vg_run_into(self.ctx, args, result, dst)
            if status:
                raise RuntimeError(f"{self.tag} failed at original node {status - 1}")
        else:
            self.rust.graph(self.tag, args, result, dst)
        if dst is not None:
            return [values[k] for k in names or self.names]
        try:
            if self.fast:
                self.shapes = [tuple(t.dims[: t.rank]) for t in result]
            # Unbound outputs are borrowed, so copy before the next call.
            for key, t in zip(self.names, result):
                a = (
                    np.ctypeslib.as_array(t.ptr, shape=(t.n,))
                    if t.n
                    else np.empty(0, np.float32)
                )
                values[key] = a.reshape(tuple(t.dims[: t.rank])).copy()
        finally:
            if self.rust is not None:
                self.rust.release()
        return [values[k] for k in names or self.names]
