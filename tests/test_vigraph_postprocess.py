import numpy as np
import pytest

from pymupdf.layout.common_util import group_node_by_edge, layout_threads
from pymupdf.layout.DocumentLayoutAnalyzer import _PageInput
from pymupdf.layout.inference.ViGraph import ViGraph


def test_sparse_edges_keep_the_upper_triangle():
    groups = group_node_by_edge(
        np.array([1, 1, 2]), np.ones(3),
        np.array([[0, 1, 1, 2], [1, 2, 0, 1]]), np.array([1, 0, 0, 1]),
        [[0, 0, 2, 3], [2, 1, 5, 4], [6, 0, 7, 3]], [1, 2],
    )
    assert [list(g["indicies"]) for g in groups] == [[0, 1], [2]]
    assert groups[0]["group_bbox"] == [0, 0, 5, 4]


def test_node_matching_preserves_ties_across_chunks():
    nodes = np.tile([0, 0, 10, 10], (257, 1))
    nodes[128] = [20, 20, 30, 30]
    lines = np.array([[0, 0, 5, 10], [5, 0, 10, 10]], dtype=np.float32)
    best, ok = ViGraph._node_to_group_lines(nodes, {"indicies": [1, 0]}, lines)
    assert not best.any()
    assert np.flatnonzero(~ok).tolist() == [128]


def test_word_cache_is_scoped_to_the_page_view():
    calls = []

    class Page:
        rotation = 0
        rect = (0, 0, 20, 20)

        def get_text(self, kind, flags=None):
            if kind == "words":
                calls.append(flags)
            return [] if kind == "words" else {"blocks": []}

    page = Page()
    for _ in range(2):
        view = _PageInput(page, False)
        view.get_text("words")
        view.get_text("words")
        view.get_text("words", flags=0)
    assert calls == [None, 0, None, 0]


def test_layout_threads_respect_override(monkeypatch):
    monkeypatch.delenv("PYMUPDF_LAYOUT_THREADS", raising=False)
    assert 1 <= layout_threads() <= 8
    monkeypatch.setenv("PYMUPDF_LAYOUT_THREADS", "1")
    assert layout_threads() == 1
    assert layout_threads(2) == 2
    monkeypatch.setenv("PYMUPDF_LAYOUT_THREADS", "0")
    assert layout_threads() == 0
    monkeypatch.setenv("PYMUPDF_LAYOUT_THREADS", "-1")
    with pytest.raises(ValueError, match="PYMUPDF_LAYOUT_THREADS"):
        layout_threads()


@pytest.mark.parametrize("version", ["0.2.3", "0.2.4"])
def test_mupack_runtime(version):
    from pymupdf.layout._native.runtime import Runtime

    runtime = Runtime(version=version)
    roles = {"stage1", "stage2", "table"}
    if version == "0.2.4":
        roles.update(("ocr_det", "ocr_rec"))
    assert set(runtime.backends) == roles
    assert set(runtime.backends.values()) == {"rust"}


def test_image_detections_without_text():
    from pymupdf.layout.runtime import Runtime

    image = np.zeros((80, 200, 3), dtype=np.uint8)
    with Runtime().request() as model:
        data = model.create_data(image, ocr_func=lambda image: ([], []))
        assert model.predict(image, data_dict=data) == []
        assert data["stage1"] is None
        # A single picture in the centre, with no graph nodes.
        data["stage1"] = dict(
            det_cls=np.array([10, -10, -10], dtype=np.float32).reshape(3, 1, 1),
            det_reg=np.full((4, 1, 1), 0.25, dtype=np.float32),
            det_ctr=np.full((1, 1, 1), 10, dtype=np.float32),
        )
        groups, detections = model.predict(image, data_dict=data, return_det=True)
        assert groups == []
        picture, = detections
        assert picture["class_name"] == "picture"
        assert picture["bbox"] == pytest.approx([50, 20, 150, 60])
        raw = model.predict(image, data_dict=data, return_raw=True, return_det=True)
        assert raw["fcos_results"] == detections


@pytest.mark.parametrize("version", ["0.2.3", "0.2.4"])
def test_runtime_environment_selects_only_the_model(monkeypatch, version):
    from pymupdf.layout.runtime import Runtime

    monkeypatch.setenv("PYMUPDF_LAYOUT_VERSION", version)
    monkeypatch.setenv("PYMUPDF_LAYOUT_NATIVE_RUNTIME", "c")
    monkeypatch.setenv("PYMUPDF_LAYOUT_BACKEND", "ort")
    monkeypatch.setenv("PYMUPDF_LAYOUT_BACKEND_STAGE1", "ort")
    runtime = Runtime.from_environment()
    assert runtime.version == version
    assert set(runtime.backends.values()) == {"rust"}
    with pytest.raises(TypeError):
        runtime.backends["stage1"] = "ort"


def test_explicit_muinfer_library(monkeypatch):
    import muinfer
    from pymupdf.layout._native import bridge

    lib = muinfer.library()
    monkeypatch.setenv("MUINFER_LIBRARY", lib._name)

    def unexpected(*args):
        pytest.fail("An explicit MuInfer library must take precedence")

    monkeypatch.setattr(muinfer, "packaged", unexpected)
    assert bridge.page_library() is lib


def test_missing_muinfer_fails_directly(monkeypatch, tmp_path):
    from pymupdf.layout._native import bridge

    monkeypatch.setenv("MUINFER_LIBRARY", str(tmp_path / "absent"))
    with pytest.raises(RuntimeError, match="Missing MuInfer library"):
        bridge.page_library()
    with pytest.raises(RuntimeError, match="page ABI"):
        bridge._page_abi(object())


def test_table_timing_keeps_legacy_key_for_inference():
    from pymupdf.layout.inference.ViGraphTable import ViGraphTable

    timing = dict(n_nodes=2, n_edges=1, total=0.5, prep=0.1, onnx=0.3, decode=0.1)
    line = ViGraphTable.format_timing(timing)
    assert "inference 0.30" in line and "onnx" not in line


def test_stage_survives_model_switches_without_affecting_other_requests():
    import pymupdf
    from pymupdf.layout.runtime import Runtime, Stage

    calls = []
    runtime = Runtime(version="0.2.3")

    def observe(ctx):
        calls.append(ctx.model.base_sha256)

    runtime.configure("test", stages=[Stage("post_stage1", observe)])
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "A document title")
        page.insert_text((72, 120), "Some text to be grouped.")
        for version in ("0.2.3", "0.2.4", "0.2.3"):
            runtime.select(version)
            assert ("ocr_rec" in runtime.backends) == (version == "0.2.4")
            expected = runtime.predict(page)
            assert not calls
            assert runtime.predict(page, customer="test") == expected
            assert calls == [runtime.base_sha256]
            calls.clear()
            with pytest.raises(ValueError, match="Unsupported ViGraph version"):
                runtime.select("unknown")
            assert runtime.version == version
            assert runtime.predict(page) == expected
    runtime.remove("test")
    with pytest.raises(KeyError):
        with runtime.request("test"):
            pytest.fail("Removed route accepted")
