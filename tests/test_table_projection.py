"""Model cells and product formatting have separate lifetimes."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import pymupdf.layout as layout
from pymupdf.layout.DocumentLayoutAnalyzer import _table_outputs
from pymupdf.layout.inference.HTMLRenderer import HTMLRenderer
from pymupdf.layout.inference.table_grid_types import CellInfo


def anchor(text, **flags):
    return CellInfo(0, 0, 1, 0, 1, text=text, bbox_indices=[0],
                    bbox=[0, 0, 25, 8], **flags)


def test_model_cells_never_store_rendered_markup():
    cell = anchor("A | B", column_header=False)
    raw = asdict(cell)
    assert "inline_html" not in raw
    group = dict(class_name="table", indicies=[0], group_bbox=(0, 0, 50, 12),
                 table_cells=[cell])
    page = SimpleNamespace(layout_information=[group], model=SimpleNamespace(style_tables=True))
    data = {"text": [cell.text], "bboxes": [cell.bbox], "spans": [[
        {"text": "A ", "bold": True}, {"text": "| "}, {"text": "B", "italic": True}
    ]]}
    _table_outputs(page, data, [group])
    table, = layout.page_table_data(page)
    assert table.to_markdown().endswith("|**A** \\| _B_|\n\n")
    assert "_html" not in vars(table)
    assert "<strong>A</strong> | <em>B</em>" in table.to_html()
    legacy, = layout.page_table_outputs(page)
    assert isinstance(legacy, tuple) and len(legacy) == 6
    assert legacy[1] == table.to_html() and legacy[-1] == [["A | B"]]
    assert asdict(cell) == raw
    cell.bbox[0] = 100
    cell.text = "edited"
    data["spans"].clear()
    assert table.boxes[0][0][0] == 0 and table.extract() == [["A | B"]]


def test_pre_model_nodes_reach_table_and_document_outputs():
    import pymupdf
    from pymupdf.layout import DocumentLayoutAnalyzer as analyzer
    from pymupdf.layout.runtime import Stage

    def replace(ctx):
        ctx.set_nodes([[5, 5, 60, 18], [5, 22, 60, 36]], ["Cell", "Added heading"])

    def group(ctx):
        ctx.groups = [
            dict(class_name="title", indicies=[1], group_bbox=[5, 22, 60, 36]),
            dict(class_name="table", indicies=[0], group_bbox=[5, 5, 60, 18],
                 table_cells=[anchor("Cell")]),
        ]

    runtime = analyzer.get_runtime()
    runtime.configure("replace", stages=[Stage("pre_model", replace), Stage("post_table", group)])
    try:
        with pymupdf.open() as doc, runtime.request("replace") as model:
            page = doc.new_page()
            page.insert_text((20, 30), "Original")
            data = model.create_data(page)
            for render in (model.to_html, model.to_xml):
                assert "Added heading" in render(page, data_dict=data)
            assert data["text"] == ["Original"]
            assert len(analyzer.predict(page, customer="replace")) == 2
            _, table = analyzer.predict(page, customer="replace", return_raw=True)
            assert table["table_output"].extract() == [["Cell"]]
    finally:
        runtime.remove("replace")


@pytest.mark.parametrize("header", ["column_header", "row_header"])
def test_reading_order_and_header_policy(header):
    cell = anchor("A&B", **{header: True})
    renderer = HTMLRenderer()
    group = {"indicies": [0]}
    spans = [[{"text": "A", "bold": True}, {"text": "&B", "bold": True}]]
    assert renderer.cell_span_resolver(group, ["A&B"], [cell.bbox], spans)(cell) == ()
    spans[0][0]["italic"] = True
    resolve = renderer._cell_html_resolver(group, ["A&B"], [cell.bbox], spans)
    assert resolve(cell) == "<em>A</em>&amp;B"
    assert resolve(anchor("B&A")) is None
    assert not hasattr(cell, "inline_html")


def test_cached_cell_styles_keep_layout_geometry_and_model_policy(monkeypatch):
    from pymupdf.layout.inference import styles

    def unexpected(*args, **kwargs):
        raise AssertionError("Matching lines need no new extraction or pairwise IoU")

    monkeypatch.setattr(styles, "_iou_matrix", unexpected)
    cell = anchor("-")
    span = dict(text="-", font="Courier", flags=8, origin=(0, 7), bbox=cell.bbox)
    line = dict(bbox=cell.bbox, spans=[span])
    page = SimpleNamespace(
        lines={"blocks": [dict(type=0, lines=[line])]}, get_text=unexpected,
        model=SimpleNamespace(style_tables=False),
    )
    group = dict(indicies=[0], group_bbox=cell.bbox, table_cells=[cell])
    data = {"text": ["-"], "bboxes": [cell.bbox]}
    _table_outputs(page, data, [group])
    assert not group["table_output"].cells[0].spans
    # Accurate glyph extents shrink a hyphen. Transfer only the style.
    styled = dict(span, bbox=(0, 4, 25, 5), char_flags=styles.CBOLD)
    blocks = [dict(type=0, lines=[dict(bbox=styled["bbox"], spans=[styled])])]
    _table_outputs(page, data, [group], style_blocks=blocks)
    assert "**`-`**" in group["table_output"].to_markdown()
    assert group["table_output"].extract() == [["-"]]
    assert not page.model.style_tables
    assert "char_flags" not in span and "spans" not in data
