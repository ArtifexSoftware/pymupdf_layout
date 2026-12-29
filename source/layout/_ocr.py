"""ViGraph 0.2.4 horizontal DB detection and greedy CTC recognition.

The released pipeline follows RapidOCR and PaddleOCR (Apache-2.0). Keep its
BGR order, input rounding, candidate limit and dictionary indexing intact.
"""

from dataclasses import dataclass
from math import ceil
from threading import Lock

import numpy as np

from . import _ocr_pixels
from ._pixels import resize_linear


@dataclass(frozen=True)
class TextLine:
    box: np.ndarray
    text: str
    det_score: float
    rec_score: float


def _image_session(session, rank):
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Expected one OCR input and output")
    x, y = inputs[0], outputs[0]
    if (
        len(x.shape) != 4
        or x.shape[1] != 3
        or len(y.shape) != rank
        or x.type != "tensor(float)"
        or y.type != "tensor(float)"
    ):
        raise ValueError("Incompatible OCR tensor signature")
    batch, _, height, width = x.shape
    if (
        isinstance(width, int)
        or (
            rank == 4
            and (isinstance(height, int) or (isinstance(batch, int) and batch != 1))
        )
        or (
            rank == 3
            and (isinstance(batch, int) or (isinstance(height, int) and height != 48))
        )
    ):
        raise ValueError("Incompatible dynamic OCR input shape")
    return x.name


class Detector:
    def __init__(self, session, components):
        self.session = session
        self.name = _image_session(session, 4)
        self.components = components

    @staticmethod
    def preprocess(bgr, pixels=None):
        h, w = bgr.shape[:2]
        scale = min(1.0, 2000.0 / max(h, w))
        short = min(h * scale, w * scale)
        if short < 736:
            scale *= 736.0 / short
        if pixels is not None:
            image = pixels(bgr, max(round(h * scale), 1), max(round(w * scale), 1))
            return image[None], scale
        if scale != 1.0:
            bgr = resize_linear(
                bgr, (max(round(w * scale), 1), max(round(h * scale), 1))
            )
        nh, nw = bgr.shape[:2]
        if nh % 32 or nw % 32:
            bgr = np.pad(bgr, ((0, -nh % 32), (0, -nw % 32), (0, 0)), mode="edge")
        blob = np.ascontiguousarray(bgr.transpose(2, 0, 1)[None], np.float32)
        blob -= np.float32(127.5)
        blob *= np.float32(1.0 / 127.5)
        return blob, scale

    def postprocess(self, prob, h, w, scale):
        regions = getattr(self.session, "regions", None)
        if regions is not None:
            stats, means = regions(prob)
        else:
            mask = _ocr_pixels.dilate((prob > 0.3).astype(np.uint8))
            labels, stats = self.components(mask)
            means = np.bincount(
                labels.ravel(), weights=prob.ravel(), minlength=len(stats)
            )
            means /= np.maximum(stats[:, 4], 1)
        for k in range(1, min(len(stats), 1001)):
            x, y, bw, bh = map(int, stats[k, :4])
            score = float(means[k])
            if min(bw, bh) < 3 or score < 0.5:
                continue
            dist = bw * bh * 1.6 / (2.0 * (bw + bh))
            x0, y0, x1, y1 = x - dist, y - dist, x + bw + dist, y + bh + dist
            if min(x1 - x0, y1 - y0) < 5:
                continue
            x0, x1 = np.clip([x0, x1], 0, w * scale) / scale
            y0, y1 = np.clip([y0, y1], 0, h * scale) / scale
            box = np.round([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).astype(np.int32)
            if box[0, 0] < box[2, 0] and box[0, 1] < box[2, 1]:
                yield box, score

    def run(self, blob):
        out = self.session.run(None, {self.name: blob})[0]
        if out.shape != (1, 1, *blob.shape[2:]):
            raise ValueError("Unexpected detector probability map")
        return out[0, 0]

    def __call__(self, bgr):
        blob, scale = self.preprocess(bgr, getattr(self.session, "pixels", None))
        return list(self.postprocess(self.run(blob), *bgr.shape[:2], scale))


class Recognizer:
    def __init__(self, session):
        self.session = session
        self.name = _image_session(session, 3)
        meta = session.get_modelmeta().custom_metadata_map
        chars = meta.get("character", "").rstrip("\n").split("\n")
        self.charset = ["blank", *chars, " "]
        if (
            not all(chars)
            or session.get_outputs()[0].shape[-1] != len(self.charset)
            or meta.get("rec_height") != "48"
            or meta.get("rec_width") != "1280"
            or float(meta.get("rec_wh_ratio", 1)) != 1.0
        ):
            raise ValueError("Incompatible OCR dictionary or recognition geometry")

    def decode(self, probs):
        ctc = getattr(self.session, "ctc", None)
        if ctc is not None:
            ids, scores = ctc(probs)
            return "".join(self.charset[i] for i in ids), float(scores.mean()) if len(
                ids
            ) else 0.0
        idx = probs.argmax(axis=1)
        keep = idx != 0
        keep[1:] &= idx[1:] != idx[:-1]
        if not keep.any():
            return "", 0.0
        return "".join(self.charset[i] for i in idx[keep]), float(
            probs.max(axis=1)[keep].mean()
        )

    def run(self, batch):
        out = self.session.run(None, {self.name: batch})[0]
        if (
            out.shape[0] != len(batch)
            or not out.shape[1]
            or out.shape[2] != len(self.charset)
        ):
            raise ValueError("Unexpected recognizer output")
        return out

    def __call__(self, crops):
        widths = [min(1280, ceil(48 * c.shape[1] / c.shape[0])) for c in crops]
        order = sorted(range(len(crops)), key=widths.__getitem__)
        results = [None] * len(crops)
        for start in range(0, len(order), 6):
            ids = order[start : start + 6]
            width = max(16, (widths[ids[-1]] + 7) // 8 * 8)
            batch = np.zeros((len(ids), 3, 48, width), np.float32)
            pixels = getattr(self.session, "pixels", None)
            for row, i in enumerate(ids):
                if pixels is not None:
                    pixels(crops[i], 48, widths[i], batch[row])
                    continue
                x = resize_linear(crops[i], (widths[i], 48))
                batch[row, :, :, : widths[i]] = (
                    x.astype(np.float32).transpose(2, 0, 1) / 255.0 - 0.5
                ) / 0.5
            for i, probs in zip(ids, self.run(batch)):
                results[i] = self.decode(probs)
        return results


class BuiltinOCR:
    """A shared detector/recognizer pair. Built-in sessions open on first use."""

    def __init__(self, factory, components=_ocr_pixels.components):
        self._factory = factory
        self._components = components
        self.reader_factory = None
        self._reader = None
        self._pair = None
        self._lock = Lock()

    def sessions(self):
        with self._lock:
            if self._pair is None:
                detector = Detector(self._factory("ocr_det"), self._components)
                recognizer = Recognizer(self._factory("ocr_rec"))
                if self.reader_factory is not None:
                    self._reader = self.reader_factory(detector.session, recognizer.session)
                self._pair = detector, recognizer
            return self._pair

    def validate(self):
        det, rec = self.sessions()
        det.run(np.zeros((1, 3, 64, 96), np.float32))
        rec.run(np.zeros((2, 3, 48, 64), np.float32))

    def lines(self, bgr):
        if bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size or bgr.dtype != np.uint8:
            raise ValueError("OCR needs a nonempty uint8 BGR image")
        det, rec = self.sessions()
        if self._reader is not None:
            return [
                TextLine(np.asarray(line.box, dtype=np.int32), line.text,
                         line.det_score, line.rec_score)
                for line in self._reader.lines(bgr)
            ]
        boxes = det(bgr)
        crops = [bgr[b[0, 1] : b[2, 1], b[0, 0] : b[2, 0]] for b, _ in boxes]
        lines = [
            TextLine(b, t, s, r)
            for (b, s), (t, r) in zip(boxes, rec(crops))
            if r >= 0.0
        ]
        return sorted(
            lines, key=lambda line: (int(line.box[0, 1]), int(line.box[0, 0]))
        )

    def __call__(self, bgr):
        lines = [line for line in self.lines(bgr) if line.text.strip()]
        return [line.box[[0, 2]].astype(float).ravel().tolist() for line in lines], [
            line.text for line in lines
        ]
