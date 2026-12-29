"""
styles.py

Style delegate for the post_create_data event (ASCII comments only).

    model.hook('post_create_data', style_hook)      # or model.enable_styles()

fills ctx.data['spans'] with one entry per line node:
    a list of {'text', 'bold', 'italic', 'underline', 'strike', 'mono',
    'sup', 'highlight'} dicts, or None when the node has no style info
    (OCR nodes, image input, a node that matches no text line).

The flags come from MuPDF: span flags (sup=1, italic=2, mono=8, bold=16)
and, with TEXT_COLLECT_STYLES, char_flags (STRIKEOUT=1, UNDERLINE=2, BOLD=8,
HIGHLIGHT=1024). A hook that wants other styles can replace data['spans'].

Underline and highlight flags of MuPDF are verified against the vector
graphics of the page (see _verify_vector_styles). MuPDF marks every thin
horizontal line near a text line as an underline and every filled rectangle
behind a text line as a highlight, so table borders and cell backgrounds
produce false styles. A flag is kept only when a line or rectangle fits the
text it is attached to.
"""
import numpy as np
import pymupdf

STRIKE, UNDER, CBOLD, HILITE = 1, 2, 8, 1024
F_SUP, F_ITALIC, F_MONO, F_BOLD = 1, 2, 8, 16

STYLE_KEYS = ('bold', 'italic', 'underline', 'strike', 'mono', 'sup',
              'highlight')

# a node matches a text line when their IoU is at least this value
MIN_IOU = 0.5

# --- vector verification (all distances are in font sizes) ---
# a real underline lies slightly below the baseline (measured 0.14 - 0.16),
# a table border under a header text lies at 0.31 - 0.40
UL_MAX_BELOW = 0.27
UL_MAX_ABOVE = 0.05
# a real underline is as long as its text; a cell border is longer
UL_X_TOL = 0.25
# a highlight rectangle may be a little wider than its text
HL_X_TOL = 0.5
# a segment must cover this part of the width of the span it confirms
MIN_COVER = 0.6
VERIFY_VECTOR_STYLES = True


def _iou_matrix(a, b):
    ax0, ay0, ax1, ay1 = (a[:, i][:, None] for i in range(4))
    bx0, by0, bx1, by1 = (b[:, i][None, :] for i in range(4))
    iw = np.clip(np.minimum(ax1, bx1) - np.maximum(ax0, bx0), 0, None)
    ih = np.clip(np.minimum(ay1, by1) - np.maximum(ay0, by0), 0, None)
    inter = iw * ih
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def _span_record(s):
    f, cf = s.get('flags', 0), s.get('char_flags', 0)
    return {
        'text': s.get('text', ''),
        'bold': bool(f & F_BOLD or cf & CBOLD),
        'italic': bool(f & F_ITALIC),
        'underline': bool(cf & UNDER),
        'strike': bool(cf & STRIKE),
        'mono': bool(f & F_MONO),
        'sup': bool(f & F_SUP),
        'highlight': bool(cf & HILITE),
    }


def _page_segments(page):
    """Thin horizontal segments and filled rectangles of the page graphics.

    Returns (segs, fills): segs are (x0, x1, y_center) of horizontal lines
    and of thin filled rectangles, fills are (x0, y0, x1, y1) of every
    filled rectangle.
    """
    segs, fills = [], []
    for d in page.get_drawings():
        has_fill = d.get('fill') is not None
        for it in d['items']:
            op = it[0]
            if op == 'l':
                p, q = it[1], it[2]
                if abs(p.y - q.y) < 0.01:
                    segs.append((min(p.x, q.x), max(p.x, q.x), p.y))
            elif op in ('re', 'qu') and has_fill:
                r = it[1] if op == 're' else it[1].rect
                fills.append((r.x0, r.y0, r.x1, r.y1))
                if r.height <= r.width and r.height < 3.0:
                    segs.append((r.x0, r.x1, 0.5 * (r.y0 + r.y1)))
    return segs, fills


def _union_x(items, lo, hi):
    """x union of the (x0, x1) items that overlap [lo, hi]; None if none."""
    xs = [(a, b) for a, b in items if b > lo and a < hi]
    if not xs:
        return None
    return min(a for a, _ in xs), max(b for _, b in xs)


def _verify_vector_styles(page, recs_by_line, meta_by_line):
    """Clear underline / highlight flags that no matching vector explains.

    recs_by_line[k][j] : style record of span j of line k.
    meta_by_line[k][j] : (x0, y0, x1, y1, baseline_y, size, horizontal).
    The records are changed in place.
    """
    need = any(r['underline'] or r['highlight']
               for recs in recs_by_line for r in recs)
    if not need:
        return
    segs, fills = _page_segments(page)
    for recs, meta in zip(recs_by_line, meta_by_line):
        ul_ext = [(m[0], m[2]) for r, m in zip(recs, meta) if r['underline']]
        hl_ext = [(m[0], m[2]) for r, m in zip(recs, meta) if r['highlight']]
        for r, (x0, y0, x1, y1, oy, size, horiz) in zip(recs, meta):
            if not horiz:
                continue            # rotated text: keep the MuPDF decision
            width = max(x1 - x0, 1e-6)
            if r['underline']:
                ok = False
                for sx0, sx1, sy in segs:
                    off = (sy - oy) / size
                    if not (-UL_MAX_ABOVE <= off <= UL_MAX_BELOW):
                        continue
                    ov = min(sx1, x1) - max(sx0, x0)
                    if ov < MIN_COVER * width:
                        continue
                    u = _union_x(ul_ext, sx0, sx1)
                    tol = UL_X_TOL * size
                    if u and sx0 >= u[0] - tol and sx1 <= u[1] + tol:
                        ok = True
                        break
                r['underline'] = ok
            if r['highlight']:
                ok = False
                cy = 0.5 * (y0 + y1)
                for fx0, fy0, fx1, fy1 in fills:
                    if not (fy0 <= cy <= fy1):
                        continue
                    ov = min(fx1, x1) - max(fx0, x0)
                    if ov < MIN_COVER * width:
                        continue
                    u = _union_x(hl_ext, fx0, fx1)
                    tol = HL_X_TOL * size
                    if u and fx0 >= u[0] - tol and fx1 <= u[1] + tol:
                        ok = True
                        break
                r['highlight'] = ok


def collect_line_styles(page, verify=None, *, blocks=None):
    """Return (boxes (L, 4) float64, spans list of L lists) of the text lines.

    verify: None uses VERIFY_VECTOR_STYLES. True checks the underline and
    highlight flags of MuPDF against the vector graphics of the page.
    """
    if verify is None:
        verify = VERIFY_VECTOR_STYLES
    flags = pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_COLLECT_STYLES
    boxes, spans, metas = [], [], []
    supplied = blocks is not None
    styles = {}
    if supplied:
        # Keep the same geometry and visible text as the layout input.
        # The caller used accurate glyph extents, which shrink punctuation.
        for block in blocks:
            for line in block.get('lines', ()):
                for s in line['spans']:
                    key = (s['origin'], s['font'], s['text'])
                    styles[key] = s.get('char_flags', 0) if key not in styles else None
        blocks = page.lines['blocks']
    else:
        blocks = page.get_text('dict', flags=flags).get('blocks', [])
    for block in blocks:
        if block.get('type') != 0:
            continue
        for line in block.get('lines', []):
            bb = line.get('bbox')
            if not bb or len(bb) != 4 or bb[2] <= bb[0] or bb[3] <= bb[1]:
                continue
            raw = line.get('spans', [])
            recs = []
            for s in raw:
                if supplied:
                    cf = styles.get((s['origin'], s['font'], s['text']))
                    if cf is not None:
                        s = dict(s, char_flags=cf)
                recs.append(_span_record(s))
            if not ''.join(r['text'] for r in recs).strip():
                continue
            dx, dy = line.get('dir', (1.0, 0.0))
            horiz = abs(dy) < 1e-3 and dx > 0
            meta = [(s['bbox'][0], s['bbox'][1], s['bbox'][2], s['bbox'][3],
                     s['origin'][1], max(float(s.get('size', 0.0)), 1e-3),
                     horiz) for s in raw]
            boxes.append(bb)
            spans.append(recs)
            metas.append(meta)
    if verify:
        _verify_vector_styles(page, spans, metas)
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4), spans


def style_hook(ctx, *, blocks=None):
    """post_create_data hook: fill ctx.data['spans'] (see the module doc)."""
    data = ctx.data
    n = len(data['text'])
    spans = [None] * n
    page = ctx.page
    if n and not isinstance(page, np.ndarray) and not data.get('from_ocr'):
        l_boxes, l_spans = collect_line_styles(page, blocks=blocks)
        if len(l_boxes):
            boxes = np.asarray(data['bboxes'], dtype=np.float64)
            # The cached page often has exactly the same line coordinates
            # and order. Use direct indexing only for distinct lines.
            if (blocks is not None and np.array_equal(boxes, l_boxes)
                    and len(set(map(tuple, boxes))) == n):
                for i, records in enumerate(l_spans):
                    if ''.join(r['text'] for r in records) == data['text'][i]:
                        spans[i] = records
                ctx.data = dict(data, spans=spans)
                return
            # Bound the pairwise workspace, keeping first-match tie breaking.
            for start in range(0, n, 128):
                iou = _iou_matrix(boxes[start:start + 128], l_boxes)
                for offset, choice in enumerate(iou.argmax(axis=1)):
                    j = int(choice)
                    if iou[offset, j] < MIN_IOU:
                        continue
                    i = start + offset
                    # Text must agree, otherwise the node was edited.
                    if ''.join(r['text'] for r in l_spans[j]) == data['text'][i]:
                        spans[i] = l_spans[j]
    # the data dict of the caller is not changed: ctx.data is replaced
    new = dict(data)
    new['spans'] = spans
    ctx.data = new


style_hook.__name__ = 'default_style'
