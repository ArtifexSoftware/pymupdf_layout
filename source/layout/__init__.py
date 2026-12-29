"""PyMuPDF layout provider backed by ViGraph."""
import pymupdf
from . import DocumentLayoutAnalyzer
from .DocumentLayoutAnalyzer import InvisibleText, get_runtime, ocr_page, prepare_ocr
from ._build import git_sha, platform_python_implementation, version, version_tuple


supports_cell_styles = True


def activate():
    if not callable(pymupdf._get_layout):
        pymupdf._get_layout = DocumentLayoutAnalyzer.predict


def page_table_data(page):
    """Return the recognized tables in reading order from the raw page layout."""
    groups = page.layout_information
    if groups is None or any(not isinstance(group, dict) for group in groups):
        page.get_layout(return_raw=True)
        groups = page.layout_information
    return [group["table_output"] for group in groups or () if "table_output" in group]


def page_table_outputs(page):
    """Compatibility API returning the original six-value tuples."""
    return [item.as_tuple() if hasattr(item, "as_tuple") else item
            for item in page_table_data(page)]


activate()


def default_ocr():
    """Offer the in-process reader only for a deployment with bundled OCR."""
    return ocr_page if get_runtime().version == "0.2.4" else None
