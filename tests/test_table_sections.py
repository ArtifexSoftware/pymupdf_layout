"""A table crop may contain text that belongs to separate layout headings."""

from copy import deepcopy

import pytest

from pymupdf.layout.inference.table_grid_types import CellInfo
from pymupdf.layout.table_sections import reconcile_tables


def sample():
    top = [0, 0, 50, 8]
    label = [0, 10, 50, 18]
    bottom = [0, 20, 50, 28]
    table = dict(class_name="table", indicies=[0, 2], bboxes=[top, bottom],
                 group_bbox=[0, 0, 50, 28], table_cells=[
                     CellInfo(0, 0, 1, 0, 1, row=0, text="A", bbox_indices=[0], bbox=top),
                     CellInfo(-1, 1, 2, 0, 1, row=1, text="B", bbox=label),
                     CellInfo(1, 2, 3, 0, 1, row=2, text="C", bbox_indices=[1], bbox=bottom),
                 ])
    heading = dict(class_name="section-header", indicies=[1], group_bbox=list(label),
                   bboxes=[label])
    return [table, heading], ["A", "B", "C"]


def test_independent_heading_and_local_indices():
    groups, texts = sample()
    original = deepcopy(groups)
    first, heading, second = reconcile_tables(groups, texts)
    assert groups == original
    assert heading is groups[1]
    assert first["indicies"] == [0] and second["indicies"] == [2]
    assert first["group_bbox"] == [0, 0, 50, 8]
    assert second["group_bbox"] == [0, 20, 50, 28]
    cell, = second["table_cells"]
    assert (cell.row, cell.row_start, cell.row_end, cell.bbox_idx) == (0, 0, 1, 0)
    assert cell.bbox_indices == [0] and cell.text == "C"
    result = [first, heading, second]
    assert reconcile_tables(result, texts) is result


@pytest.mark.parametrize("reason", ["section", "header-only"])
def test_internal_heading_stays_inside_the_grid(reason):
    groups, texts = sample()
    first, label, last = groups[0]["table_cells"]
    if reason == "section":
        label.row_section = True
    else:
        first.column_header = True
    before = deepcopy(groups)
    table, = reconcile_tables(groups, texts)
    assert groups == before
    assert table["indicies"] == [0, 1, 2]
    assert [c.text for c in table["table_cells"]] == texts
    assert [c.bbox_indices for c in table["table_cells"]] == [[0], [1], [2]]
    assert table["table_cells"][1].row_section == label.row_section


@pytest.mark.parametrize("reason", [
    "different-text", "different-position", "in-table", "span", "shared-line",
    "column-header", "ordinary-text", "missing-line", "second-cell", "ambiguous",
])
def test_ambiguous_boundaries_preserve_the_model_grid(reason):
    groups, texts = sample()
    table, heading = groups
    first, label, last = table["table_cells"]
    if reason == "different-text":
        texts[1] = "D"
    elif reason == "different-position":
        heading["group_bbox"] = [0, 24, 50, 32]
    elif reason == "in-table":
        label.bbox_indices = [0]
        label.bbox_idx = 0
    elif reason == "span":
        first.row_end = 2
    elif reason == "shared-line":
        last.bbox_indices = [0, 1]
    elif reason == "column-header":
        label.column_header = True
    elif reason == "ordinary-text":
        heading["class_name"] = "text"
    elif reason == "missing-line":
        table["indicies"].append(3)
        table["bboxes"].append([60, 0, 100, 8])
    elif reason == "second-cell":
        table["table_cells"].append(CellInfo(0, 1, 2, 1, 2, row=1, col=1, bbox_indices=[0]))
    elif reason == "ambiguous":
        groups.append(deepcopy(heading))
    assert reconcile_tables(groups, texts) is groups
