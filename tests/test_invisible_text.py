from pathlib import Path

import pymupdf
import pytest
from pymupdf.layout import InvisibleText
from pymupdf.layout.pymupdf_util import create_input_data_from_page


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
        keep = create_input_data_from_page(page, {'invisible_text': 'KEEP'})
        ignore = create_input_data_from_page(page, {'invisible_text': 'IGNORE'})
        assert keep['text'] == ['Visible Secret']
        assert ignore['text'] == ['Visible']
        assert ignore['bboxes'][0][2] <= x + 0.5


def test_invisible_only_page():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((50, 70), 'Searchable layer', render_mode=3)
        for mode in InvisibleText:
            data = create_input_data_from_page(page, {'invisible_text': mode})
            assert data['text'] == ([] if mode == InvisibleText.IGNORE else ['Searchable layer'])
        with pytest.raises(ValueError, match='invisible'):
            page.get_layout(invisible_text='invisible-typo')


def test_overlaid_text_and_mixed_line_bounds():
    # Use structured lines to control the exact overlap and nesting.
    from pymupdf.layout.pymupdf_util_base import text_extract

    box = [10, 10, 100, 20]

    def span(text, bounds, alpha=255):
        return dict(text=text, bbox=bounds, alpha=alpha)

    left = span('Left', [10, 10, 25, 20])
    right = span('Right', [40, 10, 57, 20])
    hidden = span('Hidden', [58, 10, 100, 20], alpha=0)
    mixed = dict(bbox=box, spans=[left, right, hidden])
    overlay = dict(bbox=box, spans=[span('Overlay', box, alpha=0)])
    blocks = [dict(type=2, blocks=[dict(type=0, lines=[mixed, overlay, overlay])])]

    def extract(mode):
        data = dict(bboxes=[], text=[])
        text_extract(data, [], 200, 100, blocks, mode)
        return data

    assert extract(InvisibleText.KEEP)['text'] == ['Left Right Hidden', 'Overlay']
    assert extract(InvisibleText.IGNORE) == dict(bboxes=[[10, 10, 57, 20]], text=['Left Right'])
