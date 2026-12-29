"""Model contracts and session construction for the active distribution."""

import os
from pathlib import Path
from types import MappingProxyType

from .. import _build
from ..inference.CNN4GNN import CNN4GNN
from ..inference.ocr import BuiltinOCR
from .model_pack import ROLES, config_id, encode, sha

ROOT = Path(__file__).resolve().parents[1] / "resources" / "onnx"
LAYOUTS = {"0.2.3": ("medium", 250), "0.2.4": ("small", 200)}
OCR_FILES = {"ocr_det": "ocr_det_nano.onnx", "ocr_rec": "ocr_rec_tiny_DH48.onnx"}
TABLE = "cnn4gnn_table_150-64f_multi.onnx"
PACK_ONLY = getattr(_build, "mupack_only", False) or not (ROOT / TABLE).is_file()


def _resolve(version, backend, overrides):
    if version not in LAYOUTS:
        raise ValueError(f"Unsupported ViGraph version {version!r}")
    if not PACK_ONLY:
        from ._research import resolve

        return resolve(version, backend, overrides)
    # Public wheels have no ONNX fallback. The packs authenticate their
    # weights, model identities and ABI before the first session is built.
    roles = (*ROLES, *OCR_FILES) if version == "0.2.4" else ROLES
    if set(overrides) - set(roles):
        raise ValueError(f"Unsupported MuPack roles for ViGraph {version}")
    if any(v not in ("auto", "c") for v in (backend, *overrides.values())):
        raise ValueError(
            "This ViGraph build requires MuPack models. Use the default backend "
            "and unset PYMUPDF_LAYOUT_BACKEND and per-role overrides."
        )
    from . import native

    if version == "0.2.4":
        from . import ocr

        for role in OCR_FILES:
            if not ocr.available(role):
                raise RuntimeError(
                    f"Missing MuOCR support for {role}. "
                    "Check the muocr and muruntime installations."
                )
    return MappingProxyType(dict.fromkeys(roles, "c")), native


def ort_factory(threads=0, files=OCR_FILES, replacements=None):
    if PACK_ONLY:
        # Legacy layout construction and 0.2.3 can defer OCR until first use.
        def unavailable(role):
            raise RuntimeError(f"ORT is unavailable for {role} in this MuPack build")

        return unavailable
    from ._research import ort_factory as factory

    return factory(threads, files, replacements)


def load_ocr(detector, recognizer, *, threads=0, components=None):
    if PACK_ONLY:
        raise RuntimeError("This MuPack distribution cannot load ONNX OCR models")
    from ._research import load_ocr as load

    return load(detector, recognizer, threads=threads, components=components)


class Deployment:
    """One set of versioned sessions shared across the worker's routes."""

    def __init__(
        self,
        version,
        threads,
        backend,
        backends=None,
        pack=None,
        models=None,
        small_pack=None,
        sgc_pack=None,
    ):
        self.version = version
        self.models = {role: tuple(spec) for role, spec in (models or {}).items()}
        overrides = dict(backends or {})
        for role in self.models.keys() & OCR_FILES.keys():
            overrides.setdefault(role, "ort")
        self.backends, native = _resolve(version, backend, overrides)
        for role in self.models:
            if self.backends.get(role) != "ort":
                raise ValueError(
                    f"Cannot load an ONNX replacement for {role}. "
                    "Use a compatible MuPack for native models."
                )
        changed_ocr = self.models.keys() & OCR_FILES.keys()
        if changed_ocr and changed_ocr != OCR_FILES.keys():
            raise ValueError("Supply both ocr_det and ocr_rec together")
        size, resolution = LAYOUTS[version]
        stem = f"cnn4gnn_layout_{size}"
        files = {
            "stage1": stem + "_stage1.onnx",
            "stage2": stem + "_stage2.onnx",
            "table": TABLE,
            **OCR_FILES,
        }
        config = ROOT / (stem + ".yaml")
        ort = ort_factory(threads, files, self.models)
        network = CNN4GNN
        components = None
        native_roles = {r for r in ROLES if self.backends[r] == "c"}
        split = version == "0.2.4"
        if small_pack is not None and not (split and "stage1" in native_roles):
            raise ValueError("Small pack requires native 0.2.4 Stage 1")
        if sgc_pack is not None and not (split and "stage2" in native_roles):
            raise ValueError("SGC pack requires native 0.2.4 Stage 2")
        if pack is not None and not (
            native_roles and (not split or "table" in native_roles)
        ):
            raise ValueError("No selected role uses the three-model pack")
        role_packs = {}
        self.pack = self.small_pack = self.sgc_pack = None
        if native_roles:
            from .._ocr_pixels import native_components

            for i, role in enumerate(ROLES):
                if role not in native_roles:
                    continue
                if split and role == "stage1":
                    reference = native.small_stage1()
                    selected = self.small_pack = small_pack or reference
                elif split and role == "stage2":
                    reference = native.small_stage2()
                    selected = self.sgc_pack = sgc_pack or reference
                else:
                    reference = native.DEFAULT
                    selected = self.pack = pack or reference
                if selected.abi != reference.abi:
                    raise ValueError(f"Incompatible {role} pack")
                index = 0 if split and role != "table" else i
                role_packs[role] = (selected, index)
                configs = selected.manifest["contract"]["configs"]
                resource = ROOT / files[role]
                cfg = resource.with_suffix(".yaml") if i == 2 else config
                if config_id(cfg.read_bytes()) != configs[int(i == 2)]:
                    raise ValueError(f"Incompatible {role} configuration")
                if not PACK_ONLY and (
                    sha(resource.read_bytes())
                    != reference.manifest["sources"][index]["sha256"]
                ):
                    raise ValueError(f"ViGraph model pack does not match {resource.name}")
            if not split and native_roles == set(ROLES):
                from .pipeline import NativeLayout

                network = NativeLayout
            if split and "table" in native_roles:
                from .pipeline import WindowLayout

                network = WindowLayout
            from .bridge import page_library

            if (
                page_library() is None
                and (version == "0.2.3" or "table" in native_roles)
                and hasattr(native.LIB, "vg_ocr_components")
            ):
                components = native_components(native.LIB)

        def session(path):
            role = roles[Path(path).name]
            if role in native_roles:
                selected, index = role_packs[role]
                return native.Session(
                    tuple(selected.specs)[index],
                    threads or min(8, os.cpu_count() or 1),
                    pack=selected,
                    table_mode="stream" if split and role == "table" else "winograd",
                )
            return ort(role)

        native_ocr = {role for role in OCR_FILES if self.backends.get(role) == "c"}
        if native_ocr:
            from .._ocr_pixels import native_components
            from .ocr import Session as OCRSession
            from .bridge import page_library, engine

            if page_library() is None:
                components = native_components(engine())

        def ocr_session(role):
            if role in native_ocr:
                return OCRSession(
                    role, None if PACK_ONLY else ROOT / files[role],
                    threads or min(8, os.cpu_count() or 1),
                )
            return ort(role)

        roles = {files[role]: role for role in ROLES}
        ocr = (
            BuiltinOCR(ocr_session)
            if components is None
            else BuiltinOCR(ocr_session, components)
        )
        if PACK_ONLY and version == "0.2.4":
            from muocr import Reader

            ocr.reader_factory = Reader.from_sessions
        if changed_ocr:
            ocr.validate()
        model = network(
            model_cfg_path=str(config),
            stage1_onnx_path=str(ROOT / files["stage1"]),
            stage2_onnx_path=str(ROOT / files["stage2"]),
            session_factory=session,
            ocr_func=ocr,
        )
        if (
            (model.img_w, model.img_h) != (resolution, resolution)
            or not {"margin", "nn_geo"} <= model.feature_set
            or ("node_nbr" in model._s2_in_names) != (version == "0.2.4")
            or model.stage2_half_edges != (version == "0.2.4")
        ):
            raise ValueError("Unexpected layout configuration")
        if version == "0.2.4":
            from .. import window_ops

            model.style_tables = False
            model.graph_ops = model.table_ops = window_ops
        if network is not CNN4GNN:
            from .pipeline import page_ops

            model.ops = page_ops(threads or min(8, os.cpu_count() or 1))
        if native_roles or "table" in self.models:
            model.load_table_model()
        # Preserve the correction identity of the existing native layout.
        if not split and native_roles == set(ROLES):
            # Existing 0.2.3 corrections key the original default pack by file
            # digest. Only the exact rewrapped model keeps that logical ID.
            model.base_sha256 = (
                "cea850e76f4c850a51563d5cb7f2518da09a4c461b2b27df1db06c432e214387"
                if self.pack.sha256 == "1badee626fc1407b23cdf038b31e49311f22976022bf5fcf3d95aecf788e6526"
                else self.pack.sha256
            )
        else:
            identities = {}
            for i, role in enumerate(ROLES):
                if role in native_roles:
                    selected, index = role_packs[role]
                    identities[role] = selected.manifest["sources"][index]["sha256"]
                elif role in self.models:
                    identities[role] = self.models[role][1]
                else:
                    identities[role] = sha((ROOT / files[role]).read_bytes())
            model.base_sha256 = sha(encode([version, identities]))
        self.template = model
