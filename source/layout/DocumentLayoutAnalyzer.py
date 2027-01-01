"""Bridge PyMuPDF page coordinates, OCR decisions and table cells to ViGraph."""
from contextlib import contextmanager
from enum import Enum
from functools import lru_cache
from threading import RLock

import pymupdf
from . import pymupdf_util_watermark as watermark
from .table_sections import reconcile_tables

_lock = RLock()
_TEXT_FLAGS = pymupdf.TEXT_PRESERVE_WHITESPACE
OCR_MIN_IOU = 0.1


@lru_cache(maxsize=1)
def _backend():
    from ._native.runtime import Runtime
    return Runtime.from_environment()


def get_runtime():
    """Return this worker's versioned layout runtime."""
    with _lock:
        return _backend()


@contextmanager
def _request(customer=None):
    with _lock, _backend().request(customer) as model:
        yield model


def get_model():
    with _request() as model:
        return model


class InvisibleText(str, Enum):
    """Policy for invisible PDF text in the layout input of one page."""
    KEEP_UNLESS_VISIBLE_TEXT_EXISTS = "KEEP_UNLESS_VISIBLE_TEXT_EXISTS"
    KEEP = "KEEP"
    IGNORE = "IGNORE"


_DEFAULT = InvisibleText.KEEP_UNLESS_VISIBLE_TEXT_EXISTS
_PAINTED = pymupdf.mupdf.FZ_STEXT_FILLED | pymupdf.mupdf.FZ_STEXT_STROKED


def _visible(span):
    return span.get("alpha", 255) and span.get("char_flags", _PAINTED) & _PAINTED


def _filter_text(data):
    """Filter a private DICT/RAWDICT, updating the geometry of mixed lines."""
    changed = False
    for block in data["blocks"]:
        if block["type"] != 0:
            continue
        lines = []
        for line in block["lines"]:
            spans = [s for s in line["spans"] if _visible(s)]
            if not spans:
                changed = True
                continue
            if len(spans) != len(line["spans"]):
                changed = True
                box = pymupdf.Rect(spans[0]["bbox"])
                for span in spans[1:]:
                    box |= span["bbox"]
                line.update(spans=spans, bbox=tuple(box))
            lines.append(line)
        block["lines"] = lines
    return changed


def _visible_words(data):
    """Rebuild words from painted characters only, even inside a mixed word."""
    for block in data["blocks"]:
        if block["type"] != 0:
            continue
        for i, line in enumerate(block["lines"]):
            chars = []
            box = pymupdf.Rect()
            index = 0
            for span in line["spans"]:
                if not _visible(span):
                    continue
                for char in span["chars"]:
                    if char["c"].isspace():
                        if chars:
                            yield (*box, "".join(chars), block["number"], i, index)
                            index += 1
                            chars = []
                            box = pymupdf.Rect()
                    else:
                        chars.append(char["c"])
                        box |= char["bbox"]
            if chars:
                yield (*box, "".join(chars), block["number"], i, index)


class _PageInput:
    """A read-only view shared by layout, table crops and style extraction."""

    def __init__(self, page, remove_watermarks, invisible_text=_DEFAULT):
        self.policy = InvisibleText(invisible_text)
        self.owner = None
        if page.rotation:
            # ViGraph normally calls Page.remove_rotation(), which rewrites the
            # source PDF. Read a private copy in PyMuPDF's unrotated coordinates.
            self.owner = pymupdf.open()
            self.owner.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
            page = self.owner[0]
            page.set_rotation(0)
        self.page = page
        self.rect = page.rect
        self.display_list = None
        self._words = None
        self.lines = page.get_text("dict", flags=_TEXT_FLAGS)
        if remove_watermarks is None:
            remove_watermarks = watermark.REMOVE_WATERMARKS
        if remove_watermarks:
            lines = watermark.find_watermark_lines(self.lines["blocks"], page.rect)
            if lines:
                try:
                    tp, display_list = watermark.page_without_lines(
                        page, _TEXT_FLAGS, lines, return_display_list=True)
                    self.lines = page.get_text("dict", textpage=tp)
                    self.display_list = display_list
                except Exception as exc:
                    pymupdf.message(f"Watermark text stays in the layout input: {exc}")

        # Word tuples refer to the original block and line indices. Keep
        # their directions before filtering, without changing model inputs.
        self.directions = {
            (b["number"], i): line["dir"]
            for b in self.lines["blocks"] if b["type"] == 0
            for i, line in enumerate(b["lines"]) if line["dir"] != (1, 0)
        }
        ignore = self.policy == InvisibleText.IGNORE or (
            self.policy == _DEFAULT and any(
                _visible(span) and span["text"].strip()
                for line in watermark.iter_lines(self.lines["blocks"]) for span in line["spans"]
            )
        )
        self.filtered = ignore and _filter_text(self.lines)

    def get_text(self, kind, flags=None):
        if kind == "dict" and flags == _TEXT_FLAGS:
            return self.lines
        if kind == "words" and flags is None:
            # All table crops use this same, already cleaned page view.
            if self._words is None:
                if self.filtered:
                    raw = self._extract_text("rawdict", pymupdf.TEXTFLAGS_WORDS)
                    self._words = list(_visible_words(raw))
                else:
                    self._words = self._extract_text(kind, flags)
            return self._words
        result = self._extract_text(kind, flags)
        if self.filtered and kind == "dict":
            _filter_text(result)
        return result

    def _extract_text(self, kind, flags):
        if self.display_list is None:
            return self.page.get_text(kind, flags=flags)
        if flags is None:
            flags = pymupdf.TEXTFLAGS_WORDS if kind == "words" else pymupdf.TEXTFLAGS_DICT
        tp = pymupdf.TextPage(self.display_list.get_textpage(flags))
        if kind == "rawdict":
            return tp.extractRAWDICT()
        return tp.extractWORDS() if kind == "words" else tp.extractDICT()

    def get_pixmap(self, **kwargs):
        source = self.page if self.display_list is None else self.display_list
        return source.get_pixmap(**kwargs)

    def get_drawings(self):
        return self.page.get_drawings()


def _prepare(model, page, remove_watermarks=None, invisible_text=_DEFAULT, **options):
    view = _PageInput(page, remove_watermarks, invisible_text)
    view.model = model
    return view, model.create_data(view, **options)


def prepare(page, remove_watermarks=None, invisible_text=_DEFAULT):
    with _request() as model:
        return _prepare(model, page, remove_watermarks, invisible_text)


def prepare_ocr(page, *, customer=None, invisible_text=_DEFAULT):
    """Return the OCR decision and reusable layout input for this page only."""
    with _request(customer) as model:
        view, data = _prepare(model, page, invisible_text=invisible_text)
        if data["from_ocr"]:
            return False, (page, view, data)
        needed = model.is_ocr_needed(data, 1 - OCR_MIN_IOU)
        if needed is None:
            needed = len(data["bboxes_px"]) == 0
        return bool(needed), None if needed else (page, view, data)


def _table_outputs(view, data, groups, *, style_blocks=None):
    from .inference.HTMLRenderer import HTMLRenderer
    from .inference.hooks import HookContext
    from .inference.styles import style_hook

    tables = [g for g in groups if g.get("table_cells")]
    if not tables:
        return
    from pymupdf._table_data import TableCell, TableData

    spans = data.get("spans")
    if style_blocks is not None or (view.model.style_tables and spans is None):
        ctx = HookContext(model=view.model, page=view, data=data)
        if view.model.style_tables and spans is None:
            style_hook(ctx)
        else:
            style_hook(ctx, blocks=style_blocks)
        spans = ctx.data.get("spans")
    for group in tables:
        cells = group["table_cells"]
        if HTMLRenderer._is_cell_level(cells):
            cells = group["table_cells"] = HTMLRenderer.normalize_header_cells(cells)
        resolve = None if spans is None else HTMLRenderer.cell_span_resolver(
            group, data["text"], data["bboxes"], spans
        )
        # Freeze only the product view. No page, node arrays or callbacks
        # survive in the shared projection, and raw CellInfo stays unchanged.
        anchors = tuple(TableCell(
            row=c.row, col=c.col, text=c.text, bbox=c.bbox,
            row_span=c.row_span, col_span=c.col_span,
            column_header=c.column_header, row_header=c.row_header,
            row_section=c.row_section, fillable=c.fillable,
            spans=resolve(c) if resolve else (),
        ) for c in cells)
        group["table_output"] = TableData(group["group_bbox"][:4], anchors)


def predict(page, *, return_raw=False, remove_watermarks=None, prepared_layout=None,
            customer=None, invisible_text=_DEFAULT, table_style_blocks=None, **options):
    with _request(customer) as model:
        ocr_options = {k: options[k] for k in ("use_ocr", "ocr_func", "ocr_need_iou_threshold")
                       if k in options}
        if prepared_layout is None:
            view, data = _prepare(model, page, remove_watermarks, invisible_text, **ocr_options)
        elif ocr_options:
            raise ValueError("Cannot change OCR settings on a prepared layout")
        else:
            source, view, data = prepared_layout
            if source is not page or remove_watermarks is not None or view.policy != invisible_text:
                raise ValueError("Prepared layout must match the page, watermark and invisible text settings")
            if view.model is not model:
                raise ValueError("Prepared layout belongs to another model or customer")
        # Both public views use the same table boundaries. Plain layout
        # requests need groups only and skip styling and cell projection.
        want_groups = options.pop("return_groups", False)
        result, data = model._predict_with_data(
            view, data_dict=data, return_raw=return_raw, return_groups=True, **options
        )
        if return_raw:
            groups = reconcile_tables(result["groups"], data["text"])
            _table_outputs(view, data, groups, style_blocks=table_style_blocks)
            return groups
        with_det = options.get("return_det", False)
        groups = reconcile_tables(result[0] if with_det else result, data["text"])
        primary = groups if want_groups else [
            g["group_bbox"][:4] + [g["class_name"]] for g in groups
        ]
        return (primary, result[1]) if with_det else primary


def ocr_page(page, dpi=150, language=None, keep_ocr_text=False):
    """PyMuPDF4LLM OCR callback. The bundled dictionary determines the language."""
    from pymupdf4llm.ocr.exec_ocr_interface import exec_ocr_full

    with _request() as model:
        if model.ocr_func is None:
            raise RuntimeError("Built-in MuOCR requires ViGraph 0.2.4")
        return exec_ocr_full(page, model.ocr_func.full_ocr, dpi=dpi,
                             language=language, keep_ocr_text=keep_ocr_text)
