from pathlib import Path

import pymupdf
import pytest
from pymupdf.layout import InvisibleText, prepare_ocr
from pymupdf.layout.DocumentLayoutAnalyzer import _PageInput, prepare


def test_keep_customer_slide():
    # Unmodified full fixture from pymupdf/PyMuPDF pull 5345.
    path = Path(__file__).parent / 'resources' / 'test_5343_full.pdf'
    with pymupdf.open(path) as doc:
        page = doc[0]
        point = page.search_for('Scheduling:')[0]
        center = (point.tl + point.br) / 2

        def includes_heading(**kwargs):
            page.get_layout(return_raw=True, **kwargs)
            return any(center in pymupdf.Rect(bbox)
                       for group in page.layout_information for bbox in group['bboxes'])

        assert not includes_heading()
        assert includes_heading(invisible_text=InvisibleText.KEEP)
        assert not includes_heading(invisible_text=InvisibleText.KEEP_UNLESS_VISIBLE_TEXT_EXISTS)
        assert not includes_heading()  # Earlier calls did not change the default.


@pytest.mark.parametrize('invisible', [{'render_mode': 3}, {'fill_opacity': 0}])
def test_ignore_mixed_line(invisible):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((50, 70), 'Visible', fontsize=16)
        x = 50 + pymupdf.get_text_length('Visible', fontsize=16)
        page.insert_text((x + 0.5, 70), 'Secret', fontsize=16, **invisible)
        kept, keep = prepare(page, invisible_text="KEEP")
        filtered, ignore = prepare(page, invisible_text="IGNORE")
        assert "".join(keep["text"]).replace(" ", "") == "VisibleSecret"
        assert "Secret" in "".join(w[4] for w in kept.get_text("words"))
        assert [w[4] for w in filtered.get_text("words")] == ["Visible"]
        assert ignore['text'] == ['Visible']
        assert ignore['bboxes'][0][2] <= x + 0.5


def test_invisible_only_page():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((50, 70), 'Searchable layer', render_mode=3)
        for mode in InvisibleText:
            _, data = prepare(page, invisible_text=mode)
            assert data['text'] == ([] if mode == InvisibleText.IGNORE else ['Searchable layer'])
        with pytest.raises(ValueError, match='invisible'):
            page.get_layout(invisible_text='invisible-typo')


def test_overlaid_text_and_mixed_line_bounds():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 60), "Visible")
        page.insert_text((40, 60), "Overlay", render_mode=3)
        page.insert_text((40, 90), "Right", rotate=90)
        for mode in InvisibleText:
            view = _PageInput(page, False, mode)
            lines = [line for block in view.lines["blocks"] for line in block["lines"]]
            values = [span["text"] for line in lines for span in line["spans"]]
            assert "Visible" in values and "Right" in values
            assert ("Overlay" in values) == (mode == InvisibleText.KEEP)
            assert ("Overlay" in [w[4] for w in view.get_text("words")]) == (mode == InvisibleText.KEEP)


def test_ocr_preparation_respects_mixed_line_bounds():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((50, 70), "Left Right ", fontsize=16)
        edge = 50 + pymupdf.get_text_length("Left Right ", fontsize=16)
        page.insert_text((edge, 70), "Hidden", fontsize=16, render_mode=3)

        for policy in ("KEEP", InvisibleText.IGNORE, "KEEP_UNLESS_VISIBLE_TEXT_EXISTS"):
            needed, prepared = prepare_ocr(page, invisible_text=policy)
            assert not needed
            source, view, data = prepared
            assert source is page
            expected = ["Left", "Right"]
            if policy == InvisibleText.KEEP:
                expected.append("Hidden")
                assert data["bboxes"][0][2] > edge
            else:
                assert data["bboxes"][0][2] == pytest.approx(edge, abs=0.01)
            assert [line.split() for line in data["text"]] == [expected]
            assert [word[4] for word in view.get_text("words")] == expected


def test_prepared_layout_respects_visibility_policy():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 60), "Visible")
        page.insert_text((40, 90), "Overlay", render_mode=3)
        view, data = prepare(page, invisible_text="KEEP")
        with pytest.raises(ValueError, match="invisible"):
            page.get_layout(prepared_layout=(page, view, data), invisible_text="IGNORE")
