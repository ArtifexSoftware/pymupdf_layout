"""Convert the runtime's BGR line results for the PyMuPDF4LLM callback."""

from .._ocr import BuiltinOCR as _BuiltinOCR
from .._ocr import Detector, Recognizer, TextLine

__all__ = ["BuiltinOCR", "Detector", "Recognizer", "TextLine"]


class BuiltinOCR(_BuiltinOCR):
    def full_ocr(self, rgb):
        """PyMuPDF4LLM expects RGB input and quadrilateral output."""
        if self.reader_factory is not None:
            self.sessions()
            return self._reader.full_ocr(rgb)
        return [
            (line.box.tolist(), line.text, line.rec_score)
            for line in self.lines(rgb[:, :, ::-1])
            if line.text.strip()
        ]
