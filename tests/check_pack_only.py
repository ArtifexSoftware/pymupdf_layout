"""Exercise pack-only public runtime settings on an installed 2.4 wheel."""

import sys
from functools import partial

from pymupdf.layout import _build, common_util
from pymupdf.layout._native import model_pack, models
from pymupdf.layout._native.cpu_library import BUILD
from pymupdf.layout._native.model_pack import sha
from pymupdf.layout.inference.ViGraph import CONFIG_DIR, ViGraph
from pymupdf.layout.inference.ViGraphTable import ViGraphTable
from pymupdf.layout.runtime import Runtime


def check():
    assert _build.mupack_only
    assert not hasattr(model_pack, "write_pack")
    assert not (BUILD / "_research.py").exists()
    assert not hasattr(models, "ort_factory")
    assert not list(CONFIG_DIR.parents[1].rglob("*.onnx"))
    assert len(list(CONFIG_DIR.glob("*.yaml"))) == 3
    for action in (
        lambda: common_util.session_options(1),
        lambda: models.load_ocr(None, None),
    ):
        try:
            action()
        except RuntimeError as error:
            assert "MuPack" in str(error)
        else:
            raise AssertionError("An ONNX session was allowed in a release build")
    for path in BUILD.glob("*.mupack"):
        assert path.read_bytes().startswith(b"MUPACK\x01\0")
    runtime = Runtime(threads=1)
    for version in ("0.2.3", "0.2.4"):
        runtime.select(version)
        with runtime.request() as model:
            digest = model.base_sha256
            assert isinstance(model, ViGraph)
            assert isinstance(model.table_model, ViGraphTable)
            sessions = model.session_s1, model.session_s2, model.table_model.session
            assert tuple(session.tag for session in sessions) == model_pack.ROLES
            assert model.stage2_half_edges == model.session_s2.half_edges == (version == "0.2.4")
            if version == "0.2.3":
                assert digest == "cea850e76f4c850a51563d5cb7f2518da09a4c461b2b27df1db06c432e214387"
            else:
                assert digest == "d06a6f5ee5ca502288b3318e222cdc0034c1391cc204c7e09f13866ac5ebc16b"
        for name in (("default", "small", "sgc") if version == "0.2.4" else ("default",)):
            path = BUILD / (name + ".mupack")
            runtime.reload(path, sha256=sha(path.read_bytes()), small=name == "small", sgc=name == "sgc")
        with runtime.request() as model:
            assert model.base_sha256 == digest
        for action in (
            partial(runtime.select, version, backend="ort"),
            partial(runtime.select, version, models={"stage1": ("missing.onnx", "0" * 64)}),
            partial(runtime.select, version, backends={"stage1": "ort"}),
            partial(runtime.reload_onnx, {"table": ("missing.onnx", "0" * 64)}),
        ):
            try:
                action()
            except ValueError as error:
                assert "MuPack" in str(error)
            else:
                raise AssertionError("An ORT override was accepted")
        assert runtime.version == version
        assert set(runtime.backends.values()) == {"c"}
    assert "pymupdf.layout._native._research" not in sys.modules
    assert not set(sys.modules).intersection({"onnxruntime", "vigraph", "cv2"})
    print("Verified MuPack reloads, model identity and rejected ORT overrides")


if __name__ == "__main__":
    check()
