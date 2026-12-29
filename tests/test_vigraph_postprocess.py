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
    assert "ort" not in runtime.backends.values()


@pytest.mark.parametrize("options", [{"backend": "ort"}, {"backends": {"ocr_rec": "ort"}}])
def test_mupack_rejects_ort(options):
    from pymupdf.layout._native.runtime import Runtime

    with pytest.raises(ValueError, match="MuPack"):
        Runtime(version="0.2.4", **options)


def test_missing_legacy_engine_reports_muruntime_recovery(monkeypatch):
    from pymupdf.layout._native import cpu_library

    def unavailable(path):
        raise OSError("missing library")

    monkeypatch.setattr(cpu_library, "check_cpu", lambda: "engine.so")
    monkeypatch.setattr(cpu_library.ct, "CDLL", unavailable)
    # Bypass the cache without replacing a live session's library.
    with pytest.raises(RuntimeError) as error:
        cpu_library.engine.__wrapped__()
    message = str(error.value)
    assert "engine.so" in message and isinstance(error.value.__cause__, OSError)
    assert "PYMUPDF_LAYOUT_NATIVE_RUNTIME" in message and "muruntime" in message
    assert "PYMUPDF_LAYOUT_BACKEND" not in message and "onnxruntime" not in message


def test_table_timing_keeps_legacy_key_for_inference():
    from pymupdf.layout.inference.ViGraphTable import ViGraphTable

    timing = dict(n_nodes=2, n_edges=1, total=0.5, prep=0.1, onnx=0.3, decode=0.1)
    line = ViGraphTable.format_timing(timing)
    assert "inference 0.30" in line and "onnx" not in line
