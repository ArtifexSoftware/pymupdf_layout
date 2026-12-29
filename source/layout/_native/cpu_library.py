"""Load the legacy C layout engine. MuRuntime handles Rust CPU selection."""

import ctypes as ct
import os
from pathlib import Path
from functools import cache
import platform
import sys

from muruntime import has_avx2_fma


def check_cpu():
    library = {"win32": "engine.dll", "linux": "engine.so"}.get(sys.platform)
    if (
        library is None
        or ct.sizeof(ct.c_void_p) != 8
        or platform.machine().lower() not in ("amd64", "x86_64")
    ):
        raise RuntimeError(
            "The legacy C layout engine requires Windows x64 or Linux x86-64"
        )
    # The legacy C library has no portable kernels.
    if not has_avx2_fma():
        raise RuntimeError("The legacy C layout engine requires AVX2 and FMA3")
    return library


@cache
def engine():
    library = check_cpu()
    directory = BUILD
    try:
        return ct.CDLL(str(directory / library))
    except OSError as exc:
        raise RuntimeError(
            f"Cannot load the legacy C layout engine {directory / library}. "
            "For standard PyMuPDF, unset PYMUPDF_LAYOUT_NATIVE_RUNTIME and "
            "check that the matching muruntime wheel is installed. "
            "For a C build, check PYMUPDF_LAYOUT_NATIVE_DIR and the OpenMP runtime."
        ) from exc


BUILD = Path(
    os.environ.get("PYMUPDF_LAYOUT_NATIVE_DIR") or Path(__file__).parent
).resolve()


def __getattr__(name):
    if name == "LIB":
        return engine()
    raise AttributeError(name)
