"""Install the full, standalone, and Lite products separately from local wheels."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import venv
from zipfile import ZipFile


def model_files(wheels, *, baseline=False):
    models = {}
    for path in wheels:
        with ZipFile(path) as archive:
            for name in archive.namelist():
                if not name.lower().endswith((".mupack", ".vgpack", ".yaml", ".onnx")):
                    continue
                key = Path(name).name
                data = archive.read(name)
                if baseline and key.startswith("cnn4gnn_") and key.endswith(".yaml"):
                    # Only the config file names changed. Compare every byte as before.
                    key = "vigraph_" + key.removeprefix("cnn4gnn_")
                if key.lower().endswith(".onnx"):
                    assert name == "pymupdf4llm/ocr/ocr_decision_model.onnx", name
                    assert hashlib.sha256(data).hexdigest() == (
                        "f72d8975dfc650d6761f793dad424939e70bb94a27d13de8d3507033c74fa101"
                    )
                if key.endswith(".vgpack") and baseline:
                    # Compare all bytes except the two renamed signature bytes.
                    assert data.startswith(b"VGPACK\x01\0"), key
                    key = Path(key).with_suffix(".mupack").name
                    data = b"MU" + data[2:]
                elif key.lower().endswith((".vgpack", ".mupack")):
                    assert key.endswith(".mupack") and data.startswith(b"MUPACK\x01\0"), key
                assert key not in models, key
                models[key] = hashlib.sha256(data).hexdigest()
    return models


def probe(root, args, package, setup, *extra):
    folder = root / package
    venv.create(folder, with_pip=True)
    exe = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(("PIP_", "PYMUPDF_", "MUINFER_", "PYTHON"))
    }
    env.update(PYMUPDF_LAYOUT_THREADS="1", OPENBLAS_NUM_THREADS="1")

    def run(*cmd):
        subprocess.run([exe, "-I", "-B", *cmd], cwd=folder, env=env, check=True)

    links = [args.lite] if package == "pymupdf_lite" else [args.full]
    links += args.deps
    def install(*requirements):
        run("-m", "pip", "--isolated", "install", "--disable-pip-version-check",
            "--no-index", *(f"--find-links={p}" for p in links), *requirements)

    if package == "upgrade":
        links.append(args.upgrade_from.resolve())
        install("pymupdf-layout==2.3")
        run("-m", "pip", "--isolated", "check")
        run("-c", "import onnxruntime, pymupdf; assert pymupdf.__version__ == '2.3'")
        install("--upgrade", f"pymupdf-layout=={args.version}")
        # Also exercise the normal upgrade before removing leftover packages.
        run("-m", "pip", "--isolated", "check")
        run("-c", setup, *extra, "before-cleanup")
        # Upgrading normally leaves old dependencies in place. Remove them
        # only in this disposable venv so they cannot mask regressions.
        run("-m", "pip", "--isolated", "uninstall", "-y", "onnxruntime",
            "opencv-python", "opencv-python-headless")
    else:
        install(package)
    run("-m", "pip", "--isolated", "check")
    run("-c", setup, *extra)
    if args.upgrade_from and setup == FULL:
        # Verify each extra from an environment with no ORT installation.
        if package == "upgrade":
            install(f"pymupdf4llm[ort]=={args.version}")
        else:
            links.append(args.upgrade_from.resolve())
            install(f"pymupdf[ort]=={args.version}")
        run("-m", "pip", "--isolated", "check")
        run("-c", setup, *extra, "with-ort")


FULL = """
from importlib.util import find_spec
from importlib.metadata import requires, version
from pathlib import Path
import sys
import numpy as np
import pymupdf
import pymupdf.layout as layout
import pymupdf4llm
import muocr
import muinfer

for name in ("muinfer", "muocr"):
    assert f"{name}=={version(name)}" in requires("pymupdf")
optional = {"onnxruntime", "onnx", "cv2", "vigraph", "rapidocr", "rapidocr_onnxruntime"}
if sys.argv[3:] == ["before-cleanup"]:
    print("Left after upgrade:", sorted(n for n in optional if find_spec(n)))
elif sys.argv[3:] == ["with-ort"]:
    assert find_spec("onnxruntime") and not find_spec("cv2")
else:
    assert not any(find_spec(n) for n in optional)
with pymupdf.open() as doc:
    # Use the two-line scan from check_release_host. The original 0.2.4
    # detector misses a single isolated line on a very short page.
    p = doc.new_page(width=500, height=200)
    p.insert_text((35,60), "DOCUMENT NUMBER", fontsize=26)
    p.insert_text((35,130), "TOTAL 12345", fontsize=26)
    pix = p.get_pixmap(matrix=pymupdf.Matrix(2,2))
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    Path(sys.argv[1]).write_bytes(pix.samples)

loads = []
load_pack = muocr._pack

def count_loads(root, role):
    loads.append(role)
    return load_pack(root, role)

muocr._pack = count_loads
with layout.get_runtime().request() as model:
    ocr = model.ocr_func
    assert ocr._reader is None and not loads
    result = ocr.full_ocr(rgb)
    reader = ocr._reader
    assert isinstance(reader, muocr.Reader)
    assert reader._lib is model.session_s1.rust.lib is muinfer.library()
    assert "12345" in str(result)
    assert ocr.full_ocr(rgb) == result and reader is ocr._reader
    assert ocr(rgb[:, :, ::-1])[1][0] == result[0][1]
    assert loads == ["ocr_det", "ocr_rec"]
    import json
    Path(sys.argv[2]).write_text(json.dumps(result))

# Neither page statistics nor built-in OCR should load the optional classifier.
from pymupdf4llm.helpers.utils import analyze_page
with pymupdf.open() as doc:
    page = doc.new_page(width=500, height=650)
    page.insert_image((0, 0, 500, 200), pixmap=pix)
    assert analyze_page(page, classify=False)["img_area"] > 0
    assert "12345" in pymupdf4llm.to_markdown(doc)
    assert not optional.intersection(sys.modules)
    if sys.argv[3:] == ["with-ort"]:
        with pymupdf.open() as original:
            scan = original.new_page(width=500, height=650)
            scan.insert_image((0, 0, 500, 200), pixmap=pix)
            info = analyze_page(scan)
            assert info["needs_ocr"] and abs(info["probability"] - 0.9936102032661438) < 1e-6, info
        assert optional.intersection(sys.modules) == {"onnxruntime"}
        print("Legacy classifier with opt-in ORT:", info["probability"])
"""

STANDALONE = """
from importlib.util import find_spec
import json
from pathlib import Path
import sys
import muocr
import muinfer
assert not any(find_spec(n) for n in ("pymupdf", "numpy", "onnxruntime", "cv2"))
reader = muocr.Reader()
assert reader._lib is muinfer.library()
image = Path(sys.argv[1]).read_bytes()
lines = reader.lines(image, 1000, 400, format="RGB")
assert json.loads(json.dumps([(l.box,l.text,l.rec_score) for l in lines if l.text.strip()])) == json.loads(Path(sys.argv[2]).read_bytes())
"""

LITE = """
from importlib.util import find_spec
from importlib.metadata import requires
import pymupdf
assert not any(find_spec(n) for n in ("muinfer", "muocr", "pymupdf.layout", "pymupdf4llm"))
assert not any("muocr" in r or "muinfer" in r or "onnxruntime" in r for r in requires("pymupdf_lite") or [])
with pymupdf.open() as doc:
    doc.new_page().insert_text((30, 50), "Lite 12345")
    with pymupdf.open("pdf", doc.tobytes()) as other:
        assert "Lite 12345" in other[0].get_text()
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full", type=Path)
    parser.add_argument("lite", type=Path)
    parser.add_argument("--deps", type=Path, action="append", default=[])
    parser.add_argument("--upgrade-from", type=Path, help="Local 2.3 wheels and their dependencies")
    parser.add_argument("--baseline", type=Path, nargs="+", help="Previous full wheel and optional separate OCR wheel")
    args = parser.parse_args()
    args.full, args.lite = args.full.resolve(), args.lite.resolve()
    args.deps = [p.resolve() for p in args.deps]
    core, = args.full.glob("pymupdf-*.whl")
    args.version = core.name.split("-")[1]
    runtime, = args.full.glob("muinfer-*.whl")
    ocr, = args.full.glob("muocr-*.whl")
    lite, = args.lite.glob("pymupdf_lite-*.whl")
    assert not model_files([lite, runtime])
    files = model_files([core])
    assert "ocr_decision_model.onnx" in files
    assert {k for k in files if k.endswith(".mupack")} == {
        "default.mupack", "small.mupack", "sgc.mupack"
    }
    assert set(model_files([ocr])) == {"ocr_det.mupack", "ocr_rec.mupack"}
    if args.baseline:
        assert model_files([core, ocr]) == model_files(args.baseline, baseline=True)
    with ZipFile(lite) as archive:
        assert not any(n.startswith(("pymupdf/layout/", "muocr/", "muinfer/"))
                       or "muinfer" in Path(n).name for n in archive.namelist())
    with TemporaryDirectory() as work:
        root = Path(work)
        image, expected = root / "image.rgb", root / "result.json"
        probe(root, args, "pymupdf-layout", FULL, image, expected)
        if args.upgrade_from:
            probe(root, args, "upgrade", FULL, image, expected)
        probe(root, args, "muocr", STANDALONE, image, expected)
        probe(root, args, "pymupdf_lite", LITE)
        print(json.dumps({"full": core.name, "standalone": ocr.name, "lite": lite.name,
                          "runtime": runtime.name, "result": "passed"}))


if __name__ == "__main__":
    main()
