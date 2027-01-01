"""Adapt the standalone MuOCR reader to ViGraph and PyMuPDF4LLM."""

from threading import Lock


class BuiltinOCR:
    """Share one lazy detector and recognizer per deployment."""

    def __init__(self, threads):
        self._threads = threads
        self._reader = None
        self._lock = Lock()

    def _get_reader(self):
        from muocr import Reader

        with self._lock:
            if self._reader is None:
                self._reader = Reader(threads=self._threads)
            return self._reader

    def full_ocr(self, rgb):
        return self._get_reader().full_ocr(rgb)

    def __call__(self, bgr):
        boxes = []
        texts = []
        for line in self._get_reader().lines(bgr):
            if line.text.strip():
                boxes.append([float(v) for point in (line.box[0], line.box[2]) for v in point])
                texts.append(line.text)
        return boxes, texts
