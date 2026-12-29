"""Lazy, stateless native sessions for the two bundled OCR graphs."""

import ctypes as ct
from functools import cache
from types import SimpleNamespace

import numpy as np

from .bridge import RustSession, selected
from .cpu_library import engine
from .bridge import builtin_abi, page_library
from .model_pack import ModelPack, sha
from muocr import PACKS, Image as _Image, model_path


@cache
def _image_ops(lib):
    # P1/P2 libraries only expose model sessions to this host. Keep the
    # legacy C image path when using one of those earlier deployments.
    if not hasattr(lib, "muocr_host_v1_pixels"):
        return None
    p, s = ct.c_void_p, ct.c_size_t
    lib.muocr_host_v1_pixels.argtypes = [
        ct.POINTER(_Image),
        s,
        s,
        s,
        s,
        ct.c_uint32,
        p,
        s,
    ]
    lib.muocr_host_v1_regions.argtypes = [p, s, s, s, p, p, s]
    lib.muocr_host_v1_ctc.argtypes = [p, s, p, p, s]
    return lib


def __getattr__(name):
    if name == "LIB":
        return engine()
    raise AttributeError(name)


def available(role):
    if page_library() is not None:
        return (model_path(role)).is_file()
    LIB = engine()
    return (
        hasattr(LIB, "vg_ocr_abi")
        and hasattr(LIB, "vg_ocr_run")
        and hasattr(LIB, "vg_ocr_pixels")
        and hasattr(LIB, "vg_ocr_ctc")
        and hasattr(LIB, "vg_ocr_regions")
        and (model_path(role)).is_file()
    )


@cache
def _direct():
    LIB = engine()
    LIB.vg_ocr_abi.argtypes = [ct.c_int]
    LIB.vg_ocr_abi.restype = ct.c_char_p
    LIB.vg_ocr_run.argtypes = [
        ct.c_int,
        ct.c_char_p,
        ct.c_void_p,
        ct.c_size_t,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
        ct.c_size_t,
    ]
    LIB.vg_ocr_run.restype = ct.c_int
    LIB.vg_ocr_pixels.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_int64,
        ct.c_int64,
        ct.c_int64,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
    ]
    LIB.vg_ocr_regions.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
    ]
    LIB.vg_ocr_ctc.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
    return LIB


@cache
def reference(role, resource, rust):
    if not available(role):
        raise RuntimeError(f"Missing OCR model or runtime support for {role}")
    rec = role == "ocr_rec"
    abi = (
        builtin_abi(rust, "ocr", 5 + rec)
        if rust is not None
        else _direct().vg_ocr_abi(rec).decode("ascii")
    )
    pack = ModelPack(
        model_path(role),
        abi,
        PACKS[role],
    )
    if resource is not None and sha(resource.read_bytes()) != pack.manifest["sources"][0]["sha256"]:
        raise ValueError(f"OCR model pack does not match {resource.name}")
    return pack


class Session:
    def __init__(self, role, resource, threads):
        self.pack = reference(role, resource, page_library())
        self.rec = role == "ocr_rec"
        self.threads = threads
        self.rust = (
            RustSession(6 if self.rec else 5, self.pack, threads, 0)
            if selected()
            else None
        )
        self._ops = _image_ops(self.rust.lib) if self.rust is not None else None

    def get_inputs(self):
        return [
            SimpleNamespace(
                name="x",
                type="tensor(float)",
                shape=[None, 3, 48 if self.rec else None, None],
            )
        ]

    def get_outputs(self):
        shape = [None, None, 3273] if self.rec else [1, 1, None, None]
        return [SimpleNamespace(name="fetch_name_0", type="tensor(float)", shape=shape)]

    def get_modelmeta(self):
        return SimpleNamespace(
            custom_metadata_map=self.pack.manifest["contract"]["models"][0]["metadata"]
        )

    def pixels(self, image, height, width, dst=None):
        if (
            image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or not image.size
        ):
            raise ValueError("Expected a BGR uint8 image")
        if not self.rec:
            rows, cols = (height + 31) // 32 * 32, (width + 31) // 32 * 32
            if height < 1 or width < 1 or rows * cols > (1 << 26):
                raise ValueError("Invalid padded detector image")
            dst = (
                np.zeros((3, rows, cols), np.float32)
                if self._ops is not None
                else np.empty((3, rows, cols), np.float32)
            )
        if (
            dst is None
            or dst.ndim != 3
            or dst.shape[0] != 3
            or dst.dtype != np.float32
            or not dst.flags.c_contiguous
            or not dst.flags.aligned
            or not dst.flags.writeable
            or not 0 < height <= dst.shape[1]
            or not 0 < width <= dst.shape[2]
            or np.may_share_memory(image, dst)
        ):
            raise ValueError("Invalid OCR image buffer")
        if self._ops is not None:
            # A channel-reversed RGB view and ordinary crops need no copy.
            h, w, _ = image.shape
            rgb = image.strides[2] == -1
            if rgb:
                image = image[:, :, ::-1]
            if image.strides[1:] != (3, 1) or image.strides[0] < 3 * w:
                image = np.ascontiguousarray(image)
            stride = max(image.strides[0], 3 * w)
            src = _Image(image.ctypes.data, (h - 1) * stride + 3 * w, w, h, stride, rgb)
            if self._ops.muocr_host_v1_pixels(
                ct.byref(src),
                height,
                width,
                *dst.shape[1:],
                self.rec,
                dst.ctypes.data,
                dst.size,
            ):
                raise ValueError("Invalid OCR resize")
        elif _direct().vg_ocr_pixels(
            image.ctypes.data,
            *image.shape[:2],
            *image.strides,
            dst.ctypes.data,
            *dst.shape[1:],
            height,
            width,
            self.rec,
        ):
            raise ValueError("Invalid OCR resize")
        return dst

    def regions(self, prob):
        prob = np.require(prob, dtype=np.float32, requirements=["C", "A"])
        if prob.ndim != 2:
            raise ValueError("Expected OCR probability map")
        stats = np.empty((1001, 5), np.int32)
        means = np.empty(1001, np.float64)
        if self._ops is not None:
            count = self._ops.muocr_host_v1_regions(
                prob.ctypes.data,
                prob.size,
                *prob.shape,
                stats.ctypes.data,
                means.ctypes.data,
                len(stats),
            )
        else:
            count = _direct().vg_ocr_regions(
                prob.ctypes.data, *prob.shape, stats.ctypes.data, means.ctypes.data
            )
        if count < 1:
            raise RuntimeError("Could not score OCR components")
        return stats[:count], means[:count]

    def ctc(self, probs):
        probs = np.require(probs, dtype=np.float32, requirements=["C", "A"])
        if probs.ndim != 2 or probs.shape[1] != 3273 or not 1 <= len(probs) <= 160:
            raise ValueError("Invalid OCR recognition probabilities")
        ids = np.empty(len(probs), np.int32)
        scores = np.empty(len(probs), np.float32)
        if self._ops is not None:
            n = self._ops.muocr_host_v1_ctc(
                probs.ctypes.data,
                probs.size,
                ids.ctypes.data,
                scores.ctypes.data,
                len(ids),
            )
        else:
            n = _direct().vg_ocr_ctc(
                probs.ctypes.data, len(probs), ids.ctypes.data, scores.ctypes.data
            )
        if n < 0:
            raise RuntimeError("Native CTC decoding failed")
        return ids[:n], scores[:n]

    def run(self, outputs, feeds):
        if outputs not in (None, ["fetch_name_0"]) or set(feeds) != {"x"}:
            raise ValueError("Unexpected OCR signature")
        x = feeds["x"]
        if (
            x.dtype != np.float32
            or x.ndim != 4
            or x.shape[1] != 3
            or not x.size
            or x.size > 3 * (1 << 26)
        ):
            raise ValueError("Expected a nonempty FP32 OCR image tensor")
        n, _, h, w = x.shape
        if self.rec:
            if n > 6 or h != 48 or w > 1280 or w % 8:
                raise ValueError(
                    "Expected OCR recognition batches of up to six 48px crops padded to 8"
                )
            shape = (n, w // 8, 3273)
        else:
            if n != 1 or h % 32 or w % 32:
                raise ValueError("Expected a single OCR detector image padded to 32")
            shape = (1, 1, h, w)
        x = np.ascontiguousarray(x)
        result = np.empty(shape, np.float32)
        if self.rust is not None:
            self.rust.ocr(x, result)
            return [result]
        wts = self.pack._weights
        rc = _direct().vg_ocr_run(
            self.rec,
            self.pack.abi.encode("ascii"),
            wts.ctypes.data,
            wts.nbytes,
            x.ctypes.data,
            n,
            h,
            w,
            self.threads,
            result.ctypes.data,
            result.size,
        )
        if rc:
            raise RuntimeError(f"Native OCR execution failed ({rc})")
        return [result]
