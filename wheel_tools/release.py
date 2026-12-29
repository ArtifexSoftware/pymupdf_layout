"""Build an unsigned full PyMuPDF wheel from a pinned source archive."""

import argparse
import base64
import csv
import email
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .bundle import PACKS, PREFIX, RESEARCH_MODULE, check_inference_yaml

ROOT = Path(__file__).resolve().parents[1]
MUPDF = "mupdf-1.28.7-source"
ARCHIVE_SHA = "4052527c5064dc15033f8c2d842665afd409be520c9f52945ef703e5dec9d3ea"
DECISION_SHA256 = "f72d8975dfc650d6761f793dad424939e70bb94a27d13de8d3507033c74fa101"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def extract(source, work):
    # Verify the exact bytes consumed by tarfile. Four example-project links
    # in the upstream archive are unnecessary and require Windows privileges.
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Unexpected MuPDF archive SHA-256")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        archive.extractall(
            work, members=(m for m in archive if m.isfile() or m.isdir()), filter="data"
        )
    return work / MUPDF


def check_wheel(path, standalone):
    tag = path.stem.rsplit("-", 1)[-1].split(".")[0]
    raw = tag
    if tag.startswith("manylinux"):
        raw = "linux_" + ("x86_64" if tag.endswith("x86_64") else tag.rsplit("_", 1)[1])
    if not re.fullmatch(r"win_(amd64|arm64)|linux_(x86_64|aarch64)|macosx_\d+_\d+_(arm64|x86_64)", raw):
        raise ValueError(f"Unsupported platform: {raw}")
    libs = set()
    native = PREFIX + "_native/"
    with ZipFile(path) as wheel:
        names = [item.filename for item in wheel.infolist() if not item.is_dir()]
        (record,) = (n for n in names if n.endswith(".dist-info/RECORD"))
        rows = list(csv.reader(io.StringIO(wheel.read(record).decode())))
        if len(set(names)) != len(names) or sorted(names) != sorted(
            n for n, _, _ in rows
        ):
            raise ValueError("Inconsistent wheel inventory")
        for name, digest, size in rows:
            if name == record:
                continue
            data = wheel.read(name)
            expected = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(
                b"="
            )
            if digest != "sha256=" + expected.decode() or size != str(len(data)):
                raise ValueError(f"Bad RECORD for {name}")
        tags = email.message_from_bytes(wheel.read(record[:-6] + "WHEEL")).get_all(
            "Tag", []
        )
        if "cp311-abi3-" + tag not in tags:
            raise ValueError("Wheel tag mismatch")
        meta = email.message_from_bytes(wheel.read(record[:-6] + "METADATA"))
        expected = {
            "muocr==0.3.2",
            "muruntime==0.1.0",
            "numpy",
            "psutil",
            "tabulate",
            "PyYAML",
            'onnxruntime; extra == "ort"',
        }
        if not standalone:
            expected.update(("pymupdf_layout==2.4", "pymupdf4llm==2.4"))
        if (
            meta["Name"].lower() != "pymupdf"
            or meta["Version"] != "2.4"
            or set(meta.get_all("Requires-Dist", [])) != expected
            or meta.get_all("Provides-Extra", []) != ["ort"]
        ):
            raise ValueError(
                f"Unexpected distribution metadata {meta.get_all('Requires-Dist')}"
            )
        # Only the original optional 4LLM classifier is shipped in ONNX format.
        decision = "pymupdf4llm/ocr/ocr_decision_model.onnx"
        if [n for n in names if n.lower().endswith(".onnx")] != [decision]:
            raise ValueError("Unexpected or missing ONNX model in release wheel")
        if hashlib.sha256(wheel.read(decision)).hexdigest() != DECISION_SHA256:
            raise ValueError("Unexpected 4LLM OCR decision model")
        if PREFIX + RESEARCH_MODULE in names or native + "pack_writer.py" in names:
            raise ValueError("Unexpected research backend in MuPack distribution")
        check_inference_yaml({
            n: wheel.read(n) for n in names
            if n.startswith(PREFIX) and n.lower().endswith((".yaml", ".yml"))
        })
        actual = {
            n[len(native) :]
            for n in names
            if n.startswith(native) and n.endswith((".so", ".dylib", ".dll"))
        }
        if actual != libs or any(
            Path(n).name.lower().startswith(("libomp", "libgomp", "vcomp", "libiomp"))
            for n in names
        ):
            raise ValueError(f"Unexpected native libraries {actual}")
        models = {native + key + ".mupack" for key in PACKS}
        if {n for n in names if n.lower().endswith((".mupack", ".vgpack"))} != models:
            raise ValueError("Incorrect set of model packs")
        for name, digest in PACKS.items():
            if (
                hashlib.sha256(wheel.read(native + name + ".mupack")).hexdigest()
                != digest
            ):
                raise ValueError(f"Pack mismatch for {name}")
        info = wheel.read("pymupdf/_build.py")
        if b"binary_base_sha256" in info or MUPDF.encode() not in info:
            raise ValueError("Expected a build from the pinned MuPDF sources")
        for name in ("pymupdf/_build.py", "pymupdf4llm/_build.py"):
            if any(len(line) > 1024 for line in wheel.read(name).splitlines()):
                raise ValueError(f"Unexpected Git diff or path in {name}")
    return {
        "name": path.name,
        "sha256": sha(path),
        "bytes": path.stat().st_size,
        "libraries": sorted(libs),
    }


def write_wheel(target, items, record, *, fixed_timestamp=False):
    index = io.StringIO(newline="")
    rows = csv.writer(index, lineterminator="\n")
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as dest:

        def write(name, data):
            # Metadata-only compatibility wheels are identical on every OS.
            if fixed_timestamp:
                item = ZipInfo(name)
                item.create_system = 3
                dest.writestr(item, data, compress_type=ZIP_DEFLATED)
            else:
                dest.writestr(name, data)

        for name, data in items:
            if name == record:
                continue
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            rows.writerow((name, "sha256=" + digest, len(data)))
            write(name, data)
        rows.writerow((record, "", ""))
        write(record, index.getvalue().encode())


def markers(folder):
    """Build the two metadata-only packages used during 1.x upgrades."""

    folder.mkdir()
    result = []
    for name, peer in (
        ("pymupdf4llm", "pymupdf_layout"),
        ("pymupdf_layout", "pymupdf4llm"),
    ):
        prefix = f"{name}-2.4.dist-info/"
        path = folder / f"{name}-2.4-py3-none-any.whl"
        extra = (
            'Provides-Extra: ort\nRequires-Dist: pymupdf[ort]==2.4; extra == "ort"\n'
            if name == "pymupdf4llm" else ""
        )
        metadata = (
            f"Metadata-Version: 2.1\nName: {name}\nVersion: 2.4\n"
            f"Requires-Python: >=3.11\nRequires-Dist: pymupdf==2.4\nRequires-Dist: {peer}==2.4\n{extra}\n"
            "PyMuPDF 2.4 includes this module. This empty distribution supports "
            "upgrades from 1.x. Install pymupdf for new applications.\n"
        )
        write_wheel(
            path,
            [
                (prefix + "METADATA", metadata.encode()),
                (
                    prefix + "WHEEL",
                    b"Wheel-Version: 1.0\nGenerator: PyMuPDF\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
                ),
            ],
            prefix + "RECORD",
            fixed_timestamp=True,
        )
        result.append(path)
    return result


def stage_wheels(args, out):
    """Check both pinned dependency wheels before copying either."""
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename

    supported = set(sys_tags())
    inputs = {}
    for path, pin, package, version in (
        (args.runtime, args.runtime_sha256, "muruntime", "0.1.0"),
        (args.muocr, args.muocr_sha256, "muocr", "0.3.2"),
    ):
        name, number, _, tags = parse_wheel_filename(path.name)
        data = path.read_bytes()
        if (name != package or str(number) != version or not tags & supported
                or hashlib.sha256(data).hexdigest() != pin):
            raise ValueError(f"Incompatible or unapproved {package} wheel")
        target = out / path.name
        if target.exists() and target.read_bytes() != data:
            raise FileExistsError(target)
        inputs[target] = data
    for target, data in inputs.items():
        if not target.exists():
            target.write_bytes(data)
    return {target.name: sha(target) for target in inputs}


def build(args, work):
    source = extract(args.archive, work)
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    dependencies = stage_wheels(args, out)
    x64 = platform.machine().lower() in ("amd64", "x86_64")
    env = {k: value for k, value in os.environ.items()
           if not k.startswith("PYMUPDF_SETUP_") or k == "PYMUPDF_SETUP_DEVENV"}
    for key in ("PYTHONPATH", "PYMUPDF_SYSINSTALL_ROOT", "AUDITWHEEL_PLAT"):
        env.pop(key, None)
    env.update(PYMUPDF_SETUP_PATH_LAYOUT=str(args.layout.resolve()),
               PYMUPDF_SETUP_PY_LIMITED_API="1")
    env.update(
        PYMUPDF_SETUP_MUPDF_BUILD=str(source),
        PYMUPDF_SETUP_PATH_4LLM=str(args.llm.resolve()),
        PYMUPDF_SETUP_REQUIRE_LAYOUT_4LLM="0" if args.standalone else "1",
    )

    def run(*cmd, cwd=ROOT):
        subprocess.run(cmd, cwd=cwd, env=env, check=True)

    # Invoke the same PEP 517 hook as a regular source wheel, using the
    # prepared build environment. Never retag or extract a previous wheel.
    raw = work / "wheel"
    raw.mkdir()
    run(
        sys.executable,
        "-c",
        "import setup,sys; setup.build_wheel(sys.argv[1])",
        str(raw),
        cwd=args.core,
    )
    (wheel,) = raw.glob("pymupdf-2.4-cp311-abi3-*.whl")
    check_wheel(wheel, args.standalone)
    if args.manylinux:
        plat = "manylinux_2_28_" + ("x86_64" if x64 else "aarch64")
        run("auditwheel", "show", str(wheel))
        run(
            "auditwheel",
            "repair",
            "--plat",
            plat,
            "-w",
            str(work / "repaired"),
            str(wheel),
        )
        (wheel,) = (work / "repaired").glob("*.whl")
    report = check_wheel(wheel, args.standalone)
    report["dependencies"] = dependencies
    report.update(mupdf=ARCHIVE_SHA, models=PACKS, standalone=args.standalone)
    report["python"] = platform.python_version()
    for key, repo in (
        ("core", args.core),
        ("layout", args.layout),
        ("4llm", args.llm),
    ):
        report[key] = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
    dest = out / wheel.name
    if dest.exists():
        raise FileExistsError(dest)
    if not args.standalone:
        for marker in markers(work / "markers"):
            existing = out / marker.name
            if existing.exists():
                if sha(existing) != sha(marker):
                    raise FileExistsError(existing)
            else:
                shutil.copyfile(marker, existing)
    shutil.copyfile(wheel, dest)
    dest.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--runtime-sha256", required=True)
    parser.add_argument("--muocr", type=Path, required=True)
    parser.add_argument("--muocr-sha256", required=True)
    parser.add_argument("out", type=Path)
    parser.add_argument("--core", type=Path, default=ROOT.parent / "PyMuPDF")
    parser.add_argument("--llm", type=Path, default=ROOT.parent / "pymupdf4llm")
    parser.add_argument("--layout", type=Path, default=ROOT)
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="Only for clean installations without upgrade markers",
    )
    parser.add_argument(
        "--manylinux",
        action="store_true",
        help="Repair inside a manylinux 2.28 build image",
    )
    parser.add_argument("--work-parent", type=Path)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11) or sys.implementation.name != "cpython":
        parser.error("Use CPython 3.11 to build the cp311-abi3 wheel")
    if args.manylinux and sys.platform != "linux":
        parser.error("--manylinux requires Linux")
    if sys.prefix == sys.base_prefix:
        parser.error("Run inside a prepared virtual environment for MuPDF and SWIG")
    with TemporaryDirectory(dir=args.work_parent, prefix="vg-") as folder:
        build(args, Path(folder).resolve())


if __name__ == "__main__":
    main()
