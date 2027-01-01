"""Model contracts and session construction for the active distribution."""

import os
from types import MappingProxyType

from ..inference.ViGraph import CONFIG_DIR, TABLE_CONFIG
from ..inference.ocr import BuiltinOCR
from .model_pack import OCR_ROLES, ROLES, config_id, encode, sha

LAYOUTS = {"0.2.3": ("medium", 250), "0.2.4": ("small", 200)}


def _model_backends(version):
    if version not in LAYOUTS:
        raise ValueError(f"Unsupported ViGraph version {version!r}")
    roles = (*ROLES, *OCR_ROLES) if version == "0.2.4" else ROLES
    if version == "0.2.4":
        from muocr import model_path

        for role in OCR_ROLES:
            if not model_path(role).is_file():
                raise RuntimeError(f"Missing MuOCR model for {role}")
    return MappingProxyType(dict.fromkeys(roles, "rust"))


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

    def __init__(self, version, threads, *, pack=None, small_pack=None, sgc_pack=None):
        self.version = version
        self.backends = _model_backends(version)
        split = version == "0.2.4"
        if not split and (small_pack is not None or sgc_pack is not None):
            raise ValueError("Separate stage packs require ViGraph 0.2.4")

        from . import native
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

        ocr = BuiltinOCR(threads) if split else None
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
            # Preserve the published 0.2.3 identity for the exact rewrapped pack.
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
