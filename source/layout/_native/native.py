"""Run ViGraph's MuPack graphs through MuInfer."""

import ctypes as ct
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from .bridge import RustSession, Tensor, builtin_abi, page_library
from .model_pack import ModelPack


PACK_DIR = Path(__file__).resolve().parents[1] / "resources" / "mupack"
TABLE_MODES = {"original": 0, "fused": 1, "winograd": 2, "stream": 3}


ABI = builtin_abi(page_library(), "stage1", 0)
if not (PACK_DIR / "default.mupack").is_file():
    raise RuntimeError("Missing ViGraph model pack default.mupack")
DEFAULT = ModelPack(
    PACK_DIR / "default.mupack",
    ABI,
    "1badee626fc1407b23cdf038b31e49311f22976022bf5fcf3d95aecf788e6526",
)


@cache
def small_stage1():
    if not (PACK_DIR / "small.mupack").is_file():
        raise RuntimeError("Missing ViGraph 0.2.4 Stage 1 model pack small.mupack")
    return ModelPack(
        PACK_DIR / "small.mupack",
        builtin_abi(page_library(), "stage1", 3),
        "5a81a296bcd5170514c4615b90abee54b3ff7f6aac565a5f0d44796572dd9639",
    )


@cache
def small_stage2():
    if not (PACK_DIR / "sgc.mupack").is_file():
        raise RuntimeError("Missing ViGraph 0.2.4 Stage 2 model pack sgc.mupack")
    return ModelPack(
        PACK_DIR / "sgc.mupack",
        builtin_abi(page_library(), "stage2", 4),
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
        role,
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
        spec = pack.specs[role]
        self.tag = role
        self.metadata = spec.get("metadata", {})
        self.half_edges = self.metadata.get("vigraph.half_edges") == "1"
        self.inputs = [SimpleNamespace(**i) for i in spec["inputs"]]
        self.outputs = [SimpleNamespace(name=n) for n in spec["outputs"]]
        self.names = spec["outputs"]
        self.fast = self.tag == "stage1" and optimized
        self.shapes = None
        plan = spec["id"] + (3 if pack.abi != ABI else 0)
        mode = (int(self.fast), int(gnn), TABLE_MODES[table_mode])[spec["id"]]
        self.rust = RustSession(plan, pack, threads, mode)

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
            if self.half_edges and desc.name in (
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
        if self.half_edges:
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
            self.rust.release()
        return [values[k] for k in names or self.names]
