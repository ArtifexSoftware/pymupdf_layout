"""Model contracts and session construction for the active distribution."""

import os
from types import MappingProxyType

from ..inference.ViGraph import CONFIG_DIR, TABLE_CONFIG
from ..inference.ocr import BuiltinOCR
from .model_pack import OCR_ROLES, ROLES, config_id, encode, sha

LAYOUTS = {"0.2.3": ("medium", 250), "0.2.4": ("small", 200)}


def _resolve(version, backend, overrides):
    if version not in LAYOUTS:
        raise ValueError(f"Unsupported ViGraph version {version!r}")
    roles = (*ROLES, *OCR_ROLES) if version == "0.2.4" else ROLES
    if set(overrides) - set(roles):
        raise ValueError(f"Unsupported MuPack roles for ViGraph {version}")
    if any(v not in ("auto", "c") for v in (backend, *overrides.values())):
        raise ValueError(
            "This ViGraph build requires MuPack models. Use the default backend "
            "and unset PYMUPDF_LAYOUT_BACKEND and per-role overrides."
        )
    if version == "0.2.4":
        from . import ocr

        for role in OCR_ROLES:
            if not ocr.available(role):
                raise RuntimeError(
                    f"Missing MuOCR support for {role}. "
                    "Check the muocr and muruntime installations."
                )
    return MappingProxyType(dict.fromkeys(roles, "c"))


def load_ocr(detector, recognizer, *, threads=0, components=None):
    raise RuntimeError("This MuPack distribution cannot load ONNX OCR models")


def _checked_pack(pack, reference, **configs):
    selected = pack or reference
    if selected.abi != reference.abi:
        raise ValueError(f"Incompatible MuPack for {', '.join(configs)}")
    # The shared table config is the second entry in the default pack.
    expected = selected.manifest["contract"]["configs"]
    for role, config in configs.items():
        if expected[1 if role == "table" else 0] != config:
            raise ValueError(f"Incompatible {role} configuration")
    return selected


class Deployment:
    """One set of versioned sessions shared across the worker's routes."""

    def __init__(
        self,
        version,
        threads,
        backend,
        backends=None,
        pack=None,
        *,
        small_pack=None,
        sgc_pack=None,
    ):
        self.version = version
        self.backends = _resolve(version, backend, backends or {})
        split = version == "0.2.4"
        if not split and (small_pack is not None or sgc_pack is not None):
            raise ValueError("Separate stage packs require ViGraph 0.2.4")

        from . import native
        from .bridge import engine, page_library
        from .pipeline import NativeLayout, WindowLayout, page_ops

        size, resolution = LAYOUTS[version]
        config = CONFIG_DIR / f"vigraph_layout_{size}.yaml"
        layout_id = config_id(config.read_bytes())
        table_id = config_id(TABLE_CONFIG.read_bytes())
        self.small_pack = self.sgc_pack = None
        if split:
            self.pack = _checked_pack(pack, native.DEFAULT, table=table_id)
            self.small_pack = _checked_pack(small_pack, native.small_stage1(), stage1=layout_id)
            self.sgc_pack = _checked_pack(sgc_pack, native.small_stage2(), stage2=layout_id)
        else:
            self.pack = _checked_pack(pack, native.DEFAULT, layout=layout_id, table=table_id)
        role_packs = {
            "stage1": self.small_pack or self.pack,
            "stage2": self.sgc_pack or self.pack,
            "table": self.pack,
        }
        threads = threads or min(8, os.cpu_count() or 1)

        def session(role):
            return native.Session(
                role, threads, pack=role_packs[role],
                table_mode="stream" if split and role == "table" else "winograd",
            )

        def ocr_session(role):
            if not split:
                raise RuntimeError("Built-in MuOCR requires ViGraph 0.2.4")
            from .ocr import Session

            return Session(role, threads)

        if page_library() is None and (split or hasattr(native.LIB, "vg_ocr_components")):
            from .._ocr_pixels import native_components

            ocr = BuiltinOCR(ocr_session, native_components(engine()))
        else:
            ocr = BuiltinOCR(ocr_session)
        if split:
            from muocr import Reader

            ocr.reader_factory = Reader.from_sessions
        network = WindowLayout if split else NativeLayout
        model = network(model_cfg_path=str(config), session_factory=session, ocr_func=ocr)
        if (
            (model.img_w, model.img_h) != (resolution, resolution)
            or not {"margin", "nn_geo"} <= model.feature_set
            or ("node_nbr" in model._s2_in_names) != split
            or model.stage2_half_edges != split
        ):
            raise ValueError("Unexpected layout configuration")
        if split:
            from .. import window_ops

            model.style_tables = False
            model.graph_ops = model.table_ops = window_ops
        model.ops = page_ops(threads)
        model.load_table_model()
        if not split:
            # Existing 0.2.3 corrections key the original default pack by file
            # digest. Only the exact rewrapped model keeps that logical ID.
            model.base_sha256 = (
                "cea850e76f4c850a51563d5cb7f2518da09a4c461b2b27df1db06c432e214387"
                if self.pack.sha256 == "1badee626fc1407b23cdf038b31e49311f22976022bf5fcf3d95aecf788e6526"
                else self.pack.sha256
            )
        else:
            identities = {
                role: selected.specs[role]["sha256"]
                for role, selected in role_packs.items()
            }
            model.base_sha256 = sha(encode([version, identities]))
        self.template = model
