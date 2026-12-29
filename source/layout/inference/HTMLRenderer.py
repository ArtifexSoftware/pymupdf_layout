"""
HTMLRenderer.py

Model independent HTML renderer for layout analysis results.

It turns the groups of a page into HTML. It does not know any model: it only
reads the group dicts that CNN4GNN.predict returns plus the line texts and
boxes of the page.

    renderer = HTMLRenderer(skip_header_footer=False)
    fragment = renderer.fragment(groups, texts, bboxes)   # one <div class="page">
    fragment = renderer.fragment_from(res)                # res of CNN4GNN.predict(return_raw=True)
    html     = renderer.document([fragment])              # complete document

Extra attributes of a block (block_attrs hook). The renderer does not know what they
mean; the caller decides, for example to link a block to its group in a viewer:

    renderer.fragment_from(res, block_attrs=lambda idx, group: {'data-gid': idx})

CNN4GNN.to_html(page) does all of this for one page.

Group keys that are read
    class_name   : text, title, section-header, list-item, caption, footnote,
                   formula, picture, table, page-header, page-footer
    indicies     : line numbers of the group (index into texts / bboxes)
    group_bbox   : [x1, y1, x2, y2, ...] in page points (picture label)
    table_cells  : list of CellInfo for a table group. Missing or empty (no
                   table model, or nothing recognized): the text of the group
                   is written as one paragraph.
"""

from __future__ import annotations

import html as html_module
import re
from typing import Any, Callable

import numpy as np

from pymupdf._table_data import CellTextSpan, _is_cell_level, render_cells


_SKIP_CLASSES    = {"page-header", "page-footer"}
_HEADING_CLASSES = {"title", "section-header"}
_LIST_CLASSES    = {"list-item"}
_ITALIC_CLASSES  = {"caption", "footnote"}

_ATTR_NAME = re.compile(r"^[A-Za-z_:][-\w:.]*$")
_ROOT_TAG  = re.compile(r"^<([A-Za-z][\w-]*)")

# block_attrs(group_idx, group) -> dict of attributes (or None) for the root element
BlockAttrs = Callable[[int, dict], "dict | None"]


class HTMLRenderer:
    """
    Parameters
    ----------
    title               : value of the HTML <title> tag.
    skip_header_footer  : True = page-header and page-footer groups are left
                          out. Default False (written like any other group).
    merge_spans         : rowspan / colspan for cell level tables. False =
                          merged cells are replicated over the spanned
                          positions.
    absorb_header_holes : empty header columns are absorbed by the nearest
                          header cell (colspan). Needs
                          CellInfo.bbox and merge_spans.
    mark_header_holes   : a grid hole (position without a cell) in a header row
                          (a row with a column_header cell) is written as a
                          header cell (empty <th>), like the empty corner cells
                          of a header block.  Needs the header flags.
    """

    def __init__(self, title: str = "Document",
                 skip_header_footer: bool = False,
                 merge_spans: bool = True,
                 absorb_header_holes: bool = True,
                 mark_header_holes: bool = True,
                 style_tables: bool = True) -> None:
        self.style_tables = style_tables
        self.title               = title
        self.skip_header_footer  = skip_header_footer
        self.merge_spans         = merge_spans
        self.absorb_header_holes = absorb_header_holes
        self.mark_header_holes   = mark_header_holes

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fragment(self, groups: list, texts: list, bboxes: Any,
                 skip_header_footer: bool | None = None, *,
                 block_attrs: BlockAttrs | None = None,
                 merge_spans: bool | None = None,
                 absorb_header_holes: bool | None = None,
                 mark_header_holes: bool | None = None,
                 spans: list | None = None) -> str:
        """HTML fragment (one <div class="page">) of one page.

        spans: optional style info, one entry per line node (see styles.py):
        a list of {'text', 'bold', 'italic', 'underline', 'strike', 'mono',
        'sup', 'highlight'} or None. None (the default) writes plain text.
        A table cell gets styles when the text of its nodes equals the cell
        text (white space ignored); otherwise the cell is written plain.

        groups are rendered in the given order. The number used in a figure
        label (and passed to block_attrs) is the position of the group in this
        list, also for groups that are left out.
        skip_header_footer, merge_spans, absorb_header_holes and mark_header_holes: None uses the
        value of the instance; a value is used for this call only, the
        instance is not changed.
        block_attrs: optional hook block_attrs(group_idx, group) -> dict or None.
        The attributes are written into the root element of the block. Do not
        give an attribute the block already has (class, title): it would be
        written twice.
        """
        if skip_header_footer is None:
            skip_header_footer = self.skip_header_footer
        blocks: list[str] = []
        for group_idx, group in enumerate(groups):
            if skip_header_footer and group.get("class_name") in _SKIP_CLASSES:
                continue
            block = self._render_group(group, group_idx, texts, bboxes,
                                       merge_spans, absorb_header_holes, mark_header_holes,
                                       spans)
            if block and block_attrs is not None:
                block = self._add_attrs(block, block_attrs(group_idx, group))
            if block:
                blocks.append(block)
        if not blocks:
            return '<div class="page"></div>'
        inner = "\n".join(blocks)
        return f'<div class="page">\n{inner}\n</div>'

    def fragment_from(self, res: dict, skip_header_footer: bool | None = None,
                      **kwargs: Any) -> str:
        """fragment() of a result dict, for example CNN4GNN.predict(return_raw=True).

        Needs the keys groups and texts, and the line boxes under bboxes or
        node_bboxes. Other keys are ignored, so the renderer stays independent
        of the model. kwargs: block_attrs, merge_spans, absorb_header_holes,
        mark_header_holes.
        """
        bboxes = res["bboxes"] if "bboxes" in res else res["node_bboxes"]
        return self.fragment(res["groups"], res["texts"], bboxes,
                             skip_header_footer, **kwargs)

    @staticmethod
    def _add_attrs(block: str, attrs: "dict | None") -> str:
        """Write attrs into the first tag of block. Names are checked, values are escaped."""
        if not attrs:
            return block
        m = _ROOT_TAG.match(block)
        if m is None:
            raise ValueError("block does not start with a tag: %r" % block[:40])
        parts = []
        for name, value in attrs.items():
            if not _ATTR_NAME.match(str(name)):
                raise ValueError("invalid attribute name: %r" % (name,))
            parts.append(f' {name}="{html_module.escape(str(value), quote=True)}"')
        return block[:m.end()] + "".join(parts) + block[m.end():]

    def document(self, fragments: list, title: str | None = None) -> str:
        """Complete HTML document of page fragments."""
        if title is not None:
            self.title = title
        return self._wrap_document(list(fragments))

    # ------------------------------------------------------------------
    # Document wrapper
    # ------------------------------------------------------------------

    def _wrap_document(self, page_fragments: list[str]) -> str:
        esc_title = html_module.escape(self.title)
        body      = "\n\n".join(page_fragments)
        return (
            "<!DOCTYPE html>\n"
            "<html lang=\"en\">\n"
            "<head>\n"
            "  <meta charset=\"UTF-8\">\n"
            f"  <title>{esc_title}</title>\n"
            "  <style>\n"
            "    body { font-family: sans-serif; max-width: 960px; margin: 0 auto; padding: 2rem; }\n"
            "    .page { margin-bottom: 3rem; border-bottom: 1px solid #ccc; padding-bottom: 2rem; }\n"
            "    h2 { margin-top: 1.5rem; }\n"
            "    table { border-collapse: collapse; width: 100%; margin: 1rem 0; }\n"
            "    th, td { border: 1px solid #ccc; padding: 6px 10px; text-align: left; }\n"
            "    th { background: #f0f0f0; }\n"
            "    ul { margin: 0.5rem 0; padding-left: 1.5rem; }\n"
            "    .formula { font-style: italic; }\n"
            "    .figure { color: #666; font-size: 0.9em; }\n"
            "  </style>\n"
            "</head>\n"
            "<body>\n"
            f"{body}\n"
            "</body>\n"
            "</html>"
        )

    # ------------------------------------------------------------------
    # Group rendering
    # ------------------------------------------------------------------

    def _render_group(self, group: dict, group_idx: int,
                      all_texts: list, all_bboxes: Any,
                      merge_spans: bool | None = None,
                      absorb_header_holes: bool | None = None,
                      mark_header_holes: bool | None = None,
                      spans: list | None = None) -> str:
        cls  = group.get("class_name", "text")
        if cls == "table" and not self.style_tables:
            spans = None
        text = self._group_text(group, all_texts, all_bboxes).strip()
        body = (html_module.escape(text) if spans is None else
                self._styled_body(group, all_texts, all_bboxes, spans,
                                  no_bold=cls in _HEADING_CLASSES))

        if cls == "table":
            cells = group.get("table_cells") or []
            if cells:
                return self._render_table(
                    cells,
                    self.merge_spans if merge_spans is None else merge_spans,
                    self.absorb_header_holes if absorb_header_holes is None
                    else absorb_header_holes,
                    self.mark_header_holes if mark_header_holes is None
                    else mark_header_holes,
                    cell_html=(None if spans is None else
                               self._cell_html_resolver(group, all_texts,
                                                        all_bboxes, spans)))
            # No table model, or nothing recognized: the text of the group
            # is written as it is, as a sentence.
            return f"<p>{body}</p>" if text else ""

        if cls in _HEADING_CLASSES:
            return f"<h2>{body}</h2>" if text else ""

        if cls in _LIST_CLASSES:
            return f"<ul><li>{body}</li></ul>" if text else ""

        if cls in _ITALIC_CLASSES:
            return f"<p><em>{body}</em></p>" if text else ""

        if cls == "formula":
            return f'<p class="formula">{body}</p>' if text else ""

        if cls == "picture":
            x1, y1, x2, y2 = group["group_bbox"][:4]
            label = f"Figure-{group_idx}"
            coords = f"{int(x1)},{int(y1)},{int(x2)},{int(y2)}"
            return f'<p class="figure">[<span title="{coords}">{label}</span>]</p>'

        # text, paragraph, and any unknown classes
        return f"<p>{body}</p>" if text else ""

    # ------------------------------------------------------------------
    # Inline styles (spans)
    # ------------------------------------------------------------------

    @classmethod
    def _cell_html_resolver(cls, group, all_texts, all_bboxes, spans):
        resolve = cls.cell_span_resolver(group, all_texts, all_bboxes, spans)

        def content(cell):
            pieces = resolve(cell)
            if pieces:
                return "".join(part.render() for part in pieces).strip()
            return None

        return content

    @classmethod
    def cell_span_resolver(cls, group, all_texts, all_bboxes, spans):
        """Match PDF text to a recognized anchor without modifying the model cell."""
        margin = 5
        idxs = group.get("indicies", [])

        def norm(t: str) -> str:
            return " ".join(t.split())

        def resolve(cell: Any):
            nodes = []
            for pos in getattr(cell, "bbox_indices", None) or []:
                if 0 <= pos < len(idxs):
                    i = idxs[pos]
                    if (0 <= i < len(all_texts) and 0 <= i < len(all_bboxes)
                            and all_texts[i].strip()):
                        nodes.append(i)
            if not nodes:
                return ()
            nodes.sort(key=lambda i: (all_bboxes[i][1] // margin,
                                      all_bboxes[i][0]))
            plain = " ".join(all_texts[i].strip() for i in nodes)
            if norm(plain) != norm(cell.text):
                return ()
            if not any(i < len(spans) and spans[i] for i in nodes):
                return ()
            no_bold = bool(getattr(cell, "column_header", None)
                           or getattr(cell, "row_header", None))
            parts = []
            for index, i in enumerate(nodes):
                if index:
                    parts.append(CellTextSpan(" "))
                recs = spans[i] if i < len(spans) else None
                if recs:
                    parts.extend(cls._node_spans(recs, no_bold, table=True))
                else:
                    parts.append(CellTextSpan(all_texts[i].strip().replace("\xa0", " ")))
            # Ordinary unstyled cells share the model's plain string. Retain
            # whitespace differences needed by the original HTML projection.
            if not any(p.styled for p in parts) and "".join(p.text for p in parts).strip() == cell.text.strip():
                return ()
            return tuple(parts)

        return resolve

    @staticmethod
    def _node_spans(recs, no_bold=False, *, table=False):
        """Keep style order and merge adjacent equal styles within one line."""
        runs = []
        for rec in recs:
            style = (not no_bold and bool(rec.get("bold")), bool(rec.get("italic")),
                     bool(rec.get("underline")), bool(rec.get("strike")),
                     bool(rec.get("mono")), bool(rec.get("sup")), bool(rec.get("highlight")))
            value = rec.get("text", "")
            if table:
                value = value.replace("\xa0", " ")
            if runs and runs[-1][0] == style:
                runs[-1][1] += value
            else:
                runs.append([style, value])
        if runs:
            runs[0][1] = runs[0][1].lstrip()
            runs[-1][1] = runs[-1][1].rstrip()
        return [CellTextSpan(text, *style) for style, text in runs if text]

    @classmethod
    def _styled_node(cls, recs, no_bold=False):
        return "".join(part.render() for part in cls._node_spans(recs, no_bold))

    @classmethod
    def _styled_body(cls, group: dict, all_texts: list, all_bboxes: list,
                     spans: list, no_bold: bool = False) -> str:
        """Same node order and joining as _group_text, with inline tags."""
        margin = 5
        valid = [
            (idx, all_bboxes[idx])
            for idx in group.get("indicies", [])
            if 0 <= idx < len(all_texts) and 0 <= idx < len(all_bboxes)
               and all_texts[idx].strip()
        ]
        valid.sort(key=lambda x: (x[1][1] // margin, x[1][0]))
        parts = []
        for idx, _ in valid:
            recs = spans[idx] if idx < len(spans) else None
            if recs:
                parts.append(cls._styled_node(recs, no_bold))
            else:
                parts.append(html_module.escape(all_texts[idx].strip()))
        return " ".join(parts).strip()

    # ------------------------------------------------------------------
    # Table rendering
    # ------------------------------------------------------------------

    _is_cell_level = staticmethod(_is_cell_level)

    @staticmethod
    def _render_table(cells, merge_spans=True, absorb_header_holes=False,
                      mark_header_holes=False, cell_html=None):
        if absorb_header_holes and merge_spans and _is_cell_level(cells):
            cells = HTMLRenderer.normalize_header_cells(cells)
        return render_cells(cells, merge_spans=merge_spans,
                            mark_header_holes=mark_header_holes, cell_html=cell_html)

    @staticmethod
    def _extend_header_rowspans(cells: list[Any]) -> list[Any]:
        """
        A column header cell with a hole right below it, in a
        row that is a header row (it holds a column_header cell), gets one more
        row span per hole row.  Typical case: a two row header where 'Year' sits
        in row 0 and the model predicted row_span 1, leaving an empty cell under
        it.  All columns the cell covers must be holes in that row.  Needs the
        header flags (without them the cells are returned unchanged).  Returns
        a copy with changed cells, or the input list if nothing changes."""
        import copy
        if not cells or not any(getattr(c, "column_header", None) for c in cells):
            return cells
        n_rows = max(c.row + max(1, getattr(c, "row_span", 1)) for c in cells)
        n_cols = max(c.col + max(1, getattr(c, "col_span", 1)) for c in cells)
        cover = [[None] * n_cols for _ in range(n_rows)]
        for i, c in enumerate(cells):
            for r in range(c.row, c.row + max(1, getattr(c, "row_span", 1))):
                for k in range(c.col, c.col + max(1, getattr(c, "col_span", 1))):
                    cover[r][k] = i
        hdr_rows = {r for i, c in enumerate(cells) if getattr(c, "column_header", None)
                    for r in range(c.row, c.row + max(1, getattr(c, "row_span", 1)))}
        extra = {}
        for r in range(1, n_rows):
            if r not in hdr_rows:
                continue
            for k in range(n_cols):
                if cover[r][k] is not None:
                    continue
                i = cover[r - 1][k]
                if i is None or not getattr(cells[i], "column_header", None):
                    continue
                c = cells[i]
                cols = range(c.col, c.col + max(1, getattr(c, "col_span", 1)))
                if all(cover[r][j] is None for j in cols):
                    for j in cols:
                        cover[r][j] = i
                    extra[i] = extra.get(i, 0) + 1
        if not extra:
            return cells
        out = list(cells)
        for i, n in extra.items():
            c = copy.copy(cells[i])
            if hasattr(c, "row_end"):
                c.row_end = c.row_end + n
            else:
                c.row_span = c.row_span + n
            out[i] = c
        return out

    @staticmethod
    def normalize_header_cells(cells: list[Any]) -> list[Any]:
        """
        Returns a copy of cells in which grid holes inside a
        header row are absorbed by the nearest header cell (its colspan grows).

        A hole run is absorbed only if it lies between two header cells of the
        same row (leading / trailing holes and runs next to a row_header cell
        are kept), every cell has a bbox, every hole column holds a single column
        cell elsewhere (its x position), and the extended cell has holes (not
        content) in all rows it covers.  Each hole column goes to the nearer
        neighbour by x distance, as one contiguous split.  Header row = a row
        with a column_header cell; without header flags row 0.
        """
        import copy
        if not cells:
            return cells
        cells = HTMLRenderer._extend_header_rowspans(cells)
        if any(getattr(c, "bbox", None) is None for c in cells):
            return cells
        n_rows = max(c.row + max(1, getattr(c, "row_span", 1)) for c in cells)
        n_cols = max(c.col + max(1, getattr(c, "col_span", 1)) for c in cells)
        has_flags = any(getattr(c, "column_header", None) is not None
                        or getattr(c, "row_header", None) is not None for c in cells)
        cover = [[None] * n_cols for _ in range(n_rows)]
        for i, c in enumerate(cells):
            for r in range(c.row, c.row + max(1, getattr(c, "row_span", 1))):
                for k in range(c.col, c.col + max(1, getattr(c, "col_span", 1))):
                    cover[r][k] = i

        def is_hdr(i, r):
            c = cells[i]
            if getattr(c, "row_header", None):
                return False
            return bool(getattr(c, "column_header", None)) if has_flags else r == 0

        # x center of every column from its single column cells
        xs = [[] for _ in range(n_cols)]
        for c in cells:
            if max(1, getattr(c, "col_span", 1)) == 1:
                xs[c.col].append(0.5 * (c.bbox[0] + c.bbox[2]))
        xc = [float(np.median(v)) if v else None for v in xs]

        def dist(k, i):
            if xc[k] is None:
                return None
            b = cells[i].bbox
            return max(b[0] - xc[k], xc[k] - b[2], 0.0)

        start = {i: cells[i].col for i in range(len(cells))}
        span = {i: max(1, getattr(cells[i], "col_span", 1)) for i in range(len(cells))}

        def free(i, cols):
            """True if all positions of cols in every row of cell i are holes."""
            c = cells[i]
            rows = range(c.row, c.row + max(1, getattr(c, "row_span", 1)))
            return all(cover[r][k] is None for r in rows for k in cols)

        done = False
        for r in range(n_rows):
            k = 0
            while k < n_cols:
                if cover[r][k] is not None or k == 0:
                    k += 1
                    continue
                a = k
                while k < n_cols and cover[r][k] is None:
                    k += 1
                b = k
                if b >= n_cols:
                    break
                li, ri = cover[r][a - 1], cover[r][b]
                if li is None or ri is None or li == ri or not (is_hdr(li, r) and is_hdr(ri, r)):
                    continue
                m = b - a
                if any(xc[j] is None for j in range(a, b)):
                    continue            # no column cell to place the hole: keep it
                best, best_cost = 0, None
                for s in range(m + 1):                    # first s columns go left
                    cost = (sum(dist(j, li) for j in range(a, a + s)) +
                            sum(dist(j, ri) for j in range(a + s, b)))
                    if best_cost is None or cost < best_cost - 1e-9:
                        best, best_cost = s, cost
                left_cols = list(range(a, a + best))
                right_cols = list(range(a + best, b))
                if left_cols and not free(li, left_cols):
                    continue
                if right_cols and not free(ri, right_cols):
                    continue
                for j in left_cols:
                    for rr in range(cells[li].row, cells[li].row + max(1, getattr(cells[li], "row_span", 1))):
                        cover[rr][j] = li
                for j in right_cols:
                    for rr in range(cells[ri].row, cells[ri].row + max(1, getattr(cells[ri], "row_span", 1))):
                        cover[rr][j] = ri
                span[li] += len(left_cols)
                start[ri] -= len(right_cols)
                span[ri] += len(right_cols)
                done = True
        if not done:
            return cells
        out = []
        for i, c in enumerate(cells):
            if start[i] == c.col and span[i] == max(1, getattr(c, "col_span", 1)):
                out.append(c)
                continue
            n = copy.copy(c)
            n.col = start[i]
            if hasattr(n, "col_start"):
                n.col_start = start[i]
            if hasattr(n, "col_end"):
                n.col_end = start[i] + span[i]
            else:
                n.col_span = span[i]
            out.append(n)
        return out

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _group_text(group: dict, all_texts: list[str], all_bboxes: list) -> str:
        """Join texts sorted by visual reading order within the group."""
        margin   = 5
        indicies = group.get("indicies", [])
        valid = [
            (idx, all_bboxes[idx])
            for idx in indicies
            if 0 <= idx < len(all_texts) and 0 <= idx < len(all_bboxes)
               and all_texts[idx].strip()
        ]
        valid.sort(key=lambda x: (x[1][1] // margin, x[1][0]))
        return " ".join(all_texts[idx].strip() for idx, _ in valid)
