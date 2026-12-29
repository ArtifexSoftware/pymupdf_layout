"""Build and exercise the three PyMuPDF 2.4 PRs from local Git checkouts."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .release import ARCHIVE_SHA, MUPDF, ROOT, sha


RUNTIME = "2efc73d82ffbf48bca88c095720c20c2dd07b0dd"
OCR = "792b75a946d36b90fd589cd23ee73deae7cad7de"
TABLE = Path("tests/resources/small-table.pdf")


def run(*cmd, cwd):
    subprocess.run(cmd, cwd=cwd, check=True)


def snapshot(repo, dest):
    """Build committed files only, without writing generated code into a PR."""
    changes = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo)
    if changes:
        raise ValueError(f"Expected a clean PR checkout at {repo}")
    run("git", "clone", "--quiet", "--shared", "--no-tags", repo, dest, cwd=dest.parent)
    return dest


def public_source(name, revision, work):
    source = work / name
    url = f"https://github.com/ArtifexSoftware/{name}.git"
    print(f"Fetching {url} at {revision}", flush=True)
    run("git", "init", "--quiet", source, cwd=work)
    run("git", "fetch", "--quiet", "--depth=1", "--no-tags", url, revision, cwd=source)
    run("git", "checkout", "--quiet", "--detach", revision, cwd=source)
    return source


def companion(folder, name):
    wheels = list(folder.glob(f"{name}-*.whl"))
    if len(wheels) != 1:
        raise ValueError(f"Expected one {name} wheel in {folder}")
    wheel = wheels[0]
    digest = sha(wheel)
    if wheel.with_suffix(".whl.sha256").read_text().split() != [digest, wheel.name]:
        raise ValueError(f"Checksum mismatch for {wheel.name}")
    return wheel, digest


def build(args, work):
    core = snapshot(args.core, work / "PyMuPDF")
    layout = snapshot(ROOT, work / "pymupdf_layout")
    llm = snapshot(args.llm, work / "pymupdf4llm")
    archive = args.archive or work / f"{MUPDF}.tar.gz"
    if not args.archive:
        url = f"https://mupdf.com/downloads/archive/{archive.name}"
        print(f"Downloading {url}", flush=True)
        with urlopen(url, timeout=120) as response, archive.open("xb") as dest:
            shutil.copyfileobj(response, dest)
    if sha(archive) != ARCHIVE_SHA:
        raise ValueError("Unexpected MuPDF archive SHA-256")

    print("Preparing an isolated CPython 3.11 build environment", flush=True)
    # Resolve launcher symlinks so venv finds the base interpreter's standard library.
    run(Path(sys.executable).resolve(), "-I", "-m", "venv", work / "build", cwd=work)
    python = work / "build" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    os.environ["PATH"] = str(python.parent) + os.pathsep + os.environ["PATH"]
    os.environ["VIRTUAL_ENV"] = str(python.parent.parent)
    out = work / "wheels"
    deps = out / "deps"
    deps.mkdir(parents=True)
    pip = [python, "-I", "-m", "pip", "--disable-pip-version-check"]
    requirements = ["-r", "wheel_tools/release-requirements.txt"]
    offline = ["--no-index", "--find-links", args.find_links] if args.find_links else []
    run(*pip, "download", "--only-binary=:all:", "--dest", deps, *offline, *requirements, cwd=layout)
    run(*pip, "install", "--no-index", "--find-links", deps, *requirements, cwd=layout)

    inputs = args.wheels or work / "companions"
    if not args.wheels:
        runtime_src = public_source("MuRuntime", RUNTIME, work)
        run(python, "verify.py", "--out", inputs, cwd=runtime_src)
    runtime, runtime_sha = companion(inputs, "muruntime")
    if not args.wheels:
        ocr_src = public_source("MuOCR", OCR, work)
        run(python, "verify.py", "--runtime-wheel", runtime, "--runtime-sha256", runtime_sha,
            "--out", inputs, cwd=ocr_src)
    ocr, ocr_sha = companion(inputs, "muocr")

    print("Building full PyMuPDF from the three PRs and MuPDF source", flush=True)
    if os.name == "nt":
        # pipcl reads vswhere's JSON using the native Windows code page.
        os.environ["PYTHONUTF8"] = "0"
    run(python, "-m", "wheel_tools.release", archive, out, "--work-parent", work,
        "--core", core, "--llm", llm, "--runtime", runtime, "--runtime-sha256", runtime_sha,
        "--muocr", ocr, "--muocr-sha256", ocr_sha, cwd=layout)
    wheel, = out.glob("pymupdf-2.4-*.whl")
    run(python, "-m", "wheel_tools.verify_release", wheel, core / TABLE,
        "--find-links", deps, cwd=layout)
    report = json.loads(wheel.with_suffix(".json").read_text(encoding="utf8"))
    print("Verified source revisions", flush=True)
    for name in ("core", "layout", "4llm"):
        print(f"  {name} {report[name]}")
    if not args.wheels:
        print(f"  MuRuntime {RUNTIME}\n  MuOCR {OCR}")
    shutil.copytree(out, args.out)
    print(f"Verified {args.out / wheel.name}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--core", type=Path, default=ROOT.parent / "PyMuPDF")
    p.add_argument("--llm", type=Path, default=ROOT.parent / "pymupdf4llm")
    p.add_argument("--out", type=Path, default=ROOT.parent / "review-wheels")
    p.add_argument("--archive", type=Path, help="Use a local MuPDF 1.28.7 source archive")
    p.add_argument("--wheels", type=Path, help="Trusted MuRuntime and MuOCR wheels with checksums")
    p.add_argument("--find-links", type=Path, help="Offline Python build and runtime dependencies")
    args = p.parse_args()
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 11):
        p.error("Run with CPython 3.11 for the cp311-abi3 build")
    for key, path in vars(args).items():
        if path is not None:
            setattr(args, key, path.resolve())
    if args.out.exists():
        p.error(f"Choose a new output directory: {args.out}")
    if not (args.core / TABLE).is_file() or not (args.llm / "src").is_dir():
        p.error("Check out the PyMuPDF and pymupdf4llm PRs or specify --core and --llm")
    for key in list(os.environ):
        if key.startswith(("MUOCR_", "MURUNTIME_", "VIGRAPH_", "PYMUPDF_LAYOUT_")):
            del os.environ[key]
    os.environ.pop("PYTHONPATH", None)
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    with TemporaryDirectory(prefix="pm-") as tmp:
        build(args, Path(tmp).resolve())


if __name__ == "__main__":
    main()
