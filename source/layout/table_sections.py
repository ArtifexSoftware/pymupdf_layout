"""Reconcile independent page headings with rows read from a larger table crop."""

from bisect import bisect_right
from dataclasses import replace


def _same_box(a, b):
    # Word and line boxes can differ slightly. Repeated text elsewhere on
    # the page, even in the same column, is insufficient evidence.
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return False
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - w * h)
    return w * h >= 0.8 * union


def _section(group, cells, positions):
    """Make a local grid without changing the model's cells or graph."""
    top = min(c.row for c in cells)
    remap = {old: new for new, old in enumerate(positions)}
    local = []
    for cell in cells:
        ids = [remap[i] for i in cell.bbox_indices]
        local.append(replace(cell, row=cell.row - top, row_start=cell.row_start - top,
                             row_end=cell.row_end - top, bbox_idx=ids[0], bbox_indices=ids))
    lines = [group["bboxes"][i] for i in positions]
    box = list(group["group_bbox"])
    box[:4] = [op(b[i] for b in lines) for i, op in enumerate((min, min, max, max))]
    part = dict(group, group_bbox=box, bboxes=lines, table_cells=local,
                indicies=[group["indicies"][i] for i in positions])
    # Like ViGraph's multi-table projection, retain original graph node ids
    # and diagnostics but expose only this table's decode cells and shape.
    result = group.get("table_result")
    if result:
        rows = {cell.row for cell in cells}
        view = dict(result)
        view.pop("tables", None)
        view.update(cells=[dict(c, row=c["row"] - top) for c in result["cells"] if c["row"] in rows],
                    n_rows=max(c.row_end for c in local), n_cols=max(c.col_end for c in local))
        part["table_result"] = view
    return part


def _partition(group, headings, groups):
    cells = group["table_cells"]
    cuts = {}
    for cell in cells:
        # A line owned by this table can be a genuine section label.
        if (cell.bbox_idx >= 0 or cell.bbox_indices or cell.bbox is None
                or cell.row_span != 1 or cell.column_header):
            continue
        matches = [i for i, box in headings.get(" ".join(cell.text.split()), ())
                   if _same_box(cell.bbox, box)]
        if len(matches) == 1:
            cuts[cell.row] = (cell, matches[0])
    if not cuts:
        return None

    # Only a complete heading row may divide a grid. Never cut a rowspan
    # or assign one PDF line to both sections. Ambiguous grids stay intact.
    boundaries = sorted(cuts)
    parts = [[] for _ in range(len(cuts) + 1)]
    owners = {}
    for cell in cells:
        if cell.row in cuts:
            if cell is not cuts[cell.row][0]:
                return None
            continue
        index = bisect_right(boundaries, cell.row)
        if index < len(boundaries) and cell.row_end > boundaries[index]:
            return None
        if not cell.bbox_indices:
            return None
        for pos in cell.bbox_indices:
            if owners.setdefault(pos, index) != index:
                return None
        parts[index].append(cell)

    positions = [[] for _ in parts]
    for pos in range(len(group["indicies"])):
        if pos not in owners:
            return None
        positions[owners[pos]].append(pos)
    if not owners:
        return None

    # A page heading can also be the table's own section label. Keep that
    # row in the table. In particular, never detach a column header from
    # its body. Move the heading's line references with it for styling.
    body = [any(not c.column_header and not c.row_section for c in part)
            for part in parts]
    result = []
    absorbed = set()
    anchor = None
    current, lines = parts[0], positions[0]
    for i, row in enumerate(boundaries, 1):
        cell, heading = cuts[row]
        following = parts[i]
        if current and following and (
                cell.row_section or cell.row_header or not body[i - 1] or not body[i]):
            label = groups[heading]
            if not absorbed:
                group = dict(group, indicies=list(group["indicies"]), bboxes=list(group["bboxes"]))
            absorbed.add(heading)
            first = len(group["indicies"])
            group["indicies"].extend(label["indicies"])
            group["bboxes"].extend(label["bboxes"])
            ids = list(range(first, len(group["indicies"])))
            current.append(replace(cell, bbox_idx=first, bbox_indices=ids))
            current.extend(following)
            lines.extend(ids)
            lines.extend(positions[i])
        else:
            if current:
                result.append((anchor, _section(group, current, lines)))
            anchor = heading
            current, lines = following, positions[i]
    if current:
        result.append((anchor, _section(group, current, lines)))
    return result, absorbed


def reconcile_tables(groups, texts):
    """Use existing layout lines and model cells only, without opening a page."""
    if len(groups) < 2 or not any(g.get("table_cells") for g in groups):
        return groups
    headings = {}
    for i, group in enumerate(groups):
        if group["class_name"] in ("section-header", "title"):
            text = " ".join(" ".join(texts[k] for k in group["indicies"]).split())
            if text:
                headings.setdefault(text, []).append((i, group["group_bbox"]))
    if not headings:
        return groups

    replaced = set()
    insertions = {}
    for i, group in enumerate(groups):
        if not group.get("table_cells"):
            continue
        projection = _partition(group, headings, groups)
        if projection:
            parts, absorbed = projection
            replaced.add(i)
            replaced.update(absorbed)
            for heading, part in parts:
                anchor = i if heading is None else heading
                insertions.setdefault(anchor, []).append(part)
    if not replaced:
        return groups
    output = []
    for i, group in enumerate(groups):
        if i not in replaced:
            output.append(group)
        output.extend(insertions.get(i, ()))
    return output
