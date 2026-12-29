"""Verify that the legacy C engine rejects an unsupported CPU before loading."""

import argparse
import os
import platform
import sys

import numpy as np
from numpy.lib import NumpyVersion


def check(missing, simulate):
    if NumpyVersion(np.__version__) >= "2.0.0":
        from numpy._core import _multiarray_umath as cpu
    else:
        from numpy.core import _multiarray_umath as cpu

    for key in list(os.environ):
        if key.startswith("PYMUPDF_LAYOUT_BACKEND_"):
            del os.environ[key]
    os.environ.update(
        PYMUPDF_LAYOUT_BACKEND="auto",
        PYMUPDF_LAYOUT_NATIVE_RUNTIME="c",
        PYMUPDF_LAYOUT_VERSION="0.2.4",
        PYMUPDF_LAYOUT_THREADS="1",
    )
    if simulate:
        if missing == "arm64":
            platform.machine = lambda: "aarch64"
        else:
            cpu.__cpu_features__ = dict(cpu.__cpu_features__, **{missing: False})
    if missing == "arm64":
        assert platform.machine().lower() in {"aarch64", "arm64"}
    else:
        assert not cpu.__cpu_features__[missing], (
            f"Test requires a CPU without {missing}"
        )

    attempts = []

    def audit(event, args):
        if event == "ctypes.dlopen" and str(args[0]).endswith(
            ("engine.dll", "engine.so", "muruntime.dll", "libmuruntime.so")
        ):
            attempts.append(args[0])

    sys.addaudithook(audit)
    import pymupdf.layout as layout

    try:
        layout.get_runtime()
    except RuntimeError as exc:
        expected = "x86-64" if missing == "arm64" else "AVX2 and FMA3"
        assert "legacy C" in str(exc) and expected in str(exc)
    else:
        raise AssertionError("Expected the legacy C CPU guard")
    assert not attempts
    assert "onnxruntime" not in sys.modules
    print(f"Legacy C CPU guard passed for {missing}, simulated={simulate}.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("This probe requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("missing", choices=("AVX2", "FMA3", "arm64"))
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    check(args.missing, args.simulate)
