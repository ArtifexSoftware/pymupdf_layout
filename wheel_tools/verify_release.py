"""Verify a local set of candidate wheels in a disposable Python environment."""

import argparse
import email
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import venv
from zipfile import ZipFile

from . import release
from .release import ROOT, check_wheel, markers, sha


def check_dependencies(folder, digests):
    """Authenticate both wheels before pip resolves them from the wheelhouse."""
    runtime, = folder.glob("muruntime-0.1.0-py3-none-*.whl")
    ocr = folder / "muocr-0.3.2-py3-none-any.whl"
    if {p.name: sha(p) for p in (runtime, ocr)} != digests:
        raise ValueError("Split wheel digest mismatch")


def check_build(wheel, folder, standalone):
    """Check a build and its companion files without loading target binaries."""
    if not wheel.match("pymupdf-2.4-cp311-abi3-*.whl"):
        raise ValueError(f"Unexpected distribution filename {wheel.name}")
    report = check_wheel(wheel, standalone)
    report.update(
        mupdf=release.ARCHIVE_SHA, models=release.PACKS, standalone=standalone
    )
    metadata = json.loads(wheel.with_suffix(".json").read_text(encoding="utf8"))
    check_dependencies(wheel.parent, metadata["dependencies"])
    if any(metadata.get(k) != v for k, v in report.items()):
        raise ValueError("Wheel does not match its build report")
    dependencies = []
    if not standalone:
        for marker in markers(folder):
            if sha(wheel.parent / marker.name) != sha(marker):
                raise ValueError(f"Unexpected upgrade package {marker.name}")
            dependencies.append(wheel.parent / marker.name)
    return metadata, dependencies


def check_aptest(wheel, revision):
    """Check a local Aptest candidate without promoting it to a release set."""
    report = check_wheel(wheel, False)
    results = json.loads((wheel.parent / "results.json").read_bytes())
    info = results["packages"]["pymupdf"]["muruntime"]
    check_dependencies(wheel.parent, info["dependencies"])
    if (
        info["revision"] != revision
        or info["wheels"].get(wheel.name) != report["sha256"]
    ):
        raise ValueError("Wheel or runtime does not match the Aptest build")
    report["runtime"] = revision
    report["runtime_wheel_sha256"] = info["sha256"]
    # Aptest includes project READMEs and pipcl metadata. Verify their
    # contract independently of the direct builder's fixed marker bytes.
    dependencies = []
    for name, peer in (
        ("pymupdf4llm", "pymupdf_layout"),
        ("pymupdf_layout", "pymupdf4llm"),
    ):
        path = wheel.parent / f"{name}-2.4-py3-none-any.whl"
        prefix = f"{name}-2.4.dist-info/"
        with ZipFile(path) as archive:
            meta = email.message_from_bytes(archive.read(prefix + "METADATA"))
            expected = ["pymupdf==2.4", f"{peer}==2.4"]
            if name == "pymupdf4llm":
                expected.append('pymupdf[ort]==2.4; extra == "ort"')
            if (
                sorted(archive.namelist())
                != [prefix + n for n in ("METADATA", "RECORD", "WHEEL")]
                or meta["Name"] != name
                or meta["Version"] != "2.4"
                or meta["Requires-Python"] != ">=3.11"
                or meta.get_all("Provides-Extra", []) != (["ort"] if name == "pymupdf4llm" else [])
                or sorted(meta.get_all("Requires-Dist", [])) != sorted(expected)
            ):
                raise ValueError(f"Unexpected Aptest upgrade package {name}")
        dependencies.append(path)
    return report, dependencies


def verify(wheel, fixture, folder, upgrade, standalone, links, aptest_revision=None):
    if aptest_revision is not None:
        report, dependencies = check_aptest(wheel, aptest_revision)
    else:
        report, dependencies = check_build(wheel, folder / "expected", standalone)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("PYMUPDF_", "MURUNTIME_", "VIGRAPH_", "PYTHON", "PIP_"))
    }
    env.update(PYMUPDF_LAYOUT_THREADS="1", OPENBLAS_NUM_THREADS="1")
    target = folder / "test"
    venv.create(target, with_pip=True)
    python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    def run(*args):
        subprocess.run([python, "-I", "-B", *args], check=True, env=env, cwd=folder)

    def install(*packages):
        options = ["--no-index", "--find-links", str(links)] if links else []
        run(
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--find-links",
            str(wheel.parent),
            *options,
            *packages,
        )

    if upgrade:
        install(
            *[
                f"{name}=={upgrade}"
                for name in ("pymupdf", "pymupdf4llm", "pymupdf-layout")
            ]
        )
    # Request only PyMuPDF. pip must resolve both companions and the markers.
    install(str(wheel))
    run("-m", "pip", "check")
    run(
        "-c",
        "import pymupdf,importlib.metadata as m,sys; "
        "import muocr, muruntime; "
        "assert m.version('muocr') == '0.3.2' and m.version('muruntime') == '0.1.0'; "
        "assert pymupdf.VersionBind == '2.4' and pymupdf.VersionFitz == '1.28.7'; "
        "assert all(m.version(n)=='2.4' for n in sys.argv[1:])",
        "pymupdf",
        *([] if standalone else ["pymupdf4llm", "pymupdf-layout"]),
    )
    if upgrade:
        # A successful upgrade may leave unused dependencies in the disposable
        # environment. Test the actual 2.4 requirements without those leftovers.
        run("-m", "pip", "--isolated", "uninstall", "-y", "onnxruntime",
            "opencv-python", "opencv-python-headless")
        run("-m", "pip", "check")
    run(
        "-c",
        "from importlib.util import find_spec; "
        "assert not any(find_spec(n) for n in "
        "('onnxruntime','onnx','cv2','vigraph','rapidocr','rapidocr_onnxruntime'))",
    )
    run(ROOT / "tests/check_pack_only.py")
    run(ROOT / "tests/check_release_host.py", fixture, "rust", "0.2.4")
    run(ROOT / "tests/check_rust_pages.py", fixture)
    run(ROOT / "tests/check_rust_dispatch.py", fixture)
    if sys.platform == "linux":
        run(ROOT / "tests/check_linux_fork.py", fixture)
    print(json.dumps(report), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wheel", type=Path)
    p.add_argument("fixture", type=Path)
    p.add_argument("--find-links", type=Path, help="Offline dependency directory")
    p.add_argument(
        "--aptest-revision", help="Check the Aptest wheelhouse against a runtime commit"
    )
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--upgrade-from")
    modes.add_argument("--standalone", action="store_true")
    args = p.parse_args()
    if args.standalone and args.aptest_revision is not None:
        p.error("Aptest includes both upgrade packages")
    with TemporaryDirectory(prefix="vg-check-") as tmp:
        verify(
            args.wheel.resolve(),
            args.fixture.resolve(),
            Path(tmp).resolve(),
            args.upgrade_from,
            args.standalone,
            args.find_links.resolve() if args.find_links else None,
            args.aptest_revision,
        )


if __name__ == "__main__":
    main()
