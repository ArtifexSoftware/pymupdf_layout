"""Check CPU selection in fresh installed-wheel processes, including missing features."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def check(path, mode):
    import numpy as np
    from numpy.lib import NumpyVersion

    x64 = platform.machine().lower() in ("x86_64", "amd64")
    if NumpyVersion(np.__version__) >= "2.0.0":
        from numpy._core import _multiarray_umath as cpu
    else:
        from numpy.core import _multiarray_umath as cpu
    if mode in ("AVX2", "FMA3"):
        cpu.__cpu_features__ = {**cpu.__cpu_features__, mode: False}
    if mode == "portable":
        os.environ["PYMUPDF_LAYOUT_CPU"] = "portable"
    fast = x64 and all(cpu.__cpu_features__.get(k) for k in ("AVX2", "FMA3"))
    expected = fast and mode != "portable"
    loaded = []

    def guard(event, args):
        if event == "ctypes.dlopen" and "muruntime" in Path(str(args[0])).name.lower():
            loaded.append(Path(args[0]).name)

    sys.addaudithook(guard)
    import pymupdf
    import pymupdf4llm
    from pymupdf.layout._native.bridge import library

    # Isolated Python omits the script directory from sys.path.
    from runpy import run_path

    scan = run_path(str(Path(__file__).with_name("check_release_host.py")))["scan"]

    with pymupdf.open(path) as doc:
        text = pymupdf4llm.to_markdown(doc, use_ocr=False, pages=[0])
    with pymupdf.open("pdf", scan(pymupdf)) as doc:
        ocr = pymupdf4llm.to_markdown(doc)
    if "12345" not in ocr or "|" not in text:
        raise ValueError("Missing OCR or table output")
    if library().mr_v1_cpu_profile() != int(expected) or len(loaded) != 1:
        raise ValueError(f"CPU selection error for {mode}: {loaded}")
    if not fast:
        os.environ["PYMUPDF_LAYOUT_CPU"] = "avx2"
        try:
            library()
        except RuntimeError as exc:
            if "AVX2 and FMA3" not in str(exc):
                raise
        else:
            raise ValueError("Unsafe AVX2 override allowed")
        if len(loaded) != 1:
            raise ValueError("Tried to load unsupported library")
    if {"onnxruntime", "cv2", "vigraph"}.intersection(sys.modules):
        raise ValueError("Unexpected optional dependency")
    print(
        json.dumps(
            {
                "cpu": mode,
                "library": loaded[0],
                "digest": hashlib.sha256((text + "\0" + ocr).encode()).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture", type=Path)
    p.add_argument("--case")
    args = p.parse_args()
    if args.case:
        check(args.fixture, args.case)
    else:
        cases = ["auto", "portable"]
        if platform.machine().lower() in ("x86_64", "amd64"):
            cases.extend(("AVX2", "FMA3"))
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("PYMUPDF_LAYOUT_") and k != "MURUNTIME_LIBRARY"
        }
        env["PYMUPDF_LAYOUT_THREADS"] = "1"
        hashes = set()
        for mode in cases:
            result = subprocess.check_output(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    __file__,
                    str(args.fixture),
                    "--case",
                    mode,
                ],
                text=True,
                env=env,
            )
            item = json.loads(result.splitlines()[-1])
            print(json.dumps(item), flush=True)
            hashes.add(item["digest"])
        if len(hashes) != 1:
            raise ValueError("Table or OCR differs across profiles")
