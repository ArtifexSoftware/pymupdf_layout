"""Build table graph inputs and decode cells, spans and multiple tables from numeric inputs."""

from __future__ import annotations

import numpy as np

from ._table_pixels import bgr_to_gray, resize_area, resize_linear
from .common_util import get_text_pattern as _get_text_pattern
from . import fast_ops as _fast_ops

EDGE_CHANNELS = ('same_cell', 'same_row', 'same_col', 'same_table')
N_BASE_CHANNELS = 3             # same_cell, same_row, same_col
TABLE_CHANNEL = 3               # index of same_table

# Input construction defaults.  The training dataset and the inference module
# both read their settings from model.yaml (data / data.table) and fall back to
# these values, so a key that is missing there means the same in both places.
TABLE_INPUT_DEFAULTS = {
    'image_size': (512, 512),       # (width, height) of the model input
    'vertical_gap': 0.3,
    'node_granularity': 'line',
    'candidate_mode': 'union',
    'k_side': 3,
    'band_thr': 0.3,
    'min_inside': 0.5,
    'max_nodes': 1000,
    'max_span': 16,
    'use_margin': True,
    'use_nn_geo': True,
}


def text_content_features(texts) -> np.ndarray:
    """(N, 42) float32 node content features: the 40 dim text pattern of the
    layout package followed by the digit ratio and the symbol ratio."""
    get_text_pattern = _get_text_pattern

    def ratios(t):
        m = len(t)
        if m == 0:
            return [0.0, 0.0]
        return [sum(c.isdigit() for c in t) / m,
                sum((not c.isalnum()) and (not c.isspace()) for c in t) / m]
    rows = [list(get_text_pattern(t, return_vector=True)) + ratios(t) for t in texts]
    return np.asarray(rows, dtype=np.float32).reshape(len(texts), 42)


# ======================================================================
# 1. Coordinate transforms
# ======================================================================

def _as_boxes(bboxes) -> np.ndarray:
    return np.asarray(bboxes, dtype=np.float32).reshape(-1, 4)


def select_nodes_in_table(bboxes, table_bbox, min_inside: float = 0.5) -> np.ndarray:
    """Indices of boxes whose area lies at least `min_inside` inside table_bbox."""
    b = _as_boxes(bboxes)
    if len(b) == 0:
        return np.zeros(0, dtype=np.int64)
    t = np.asarray(table_bbox, dtype=np.float32)
    iw = np.clip(np.minimum(b[:, 2], t[2]) - np.maximum(b[:, 0], t[0]), 0, None)
    ih = np.clip(np.minimum(b[:, 3], t[3]) - np.maximum(b[:, 1], t[1]), 0, None)
    area = np.clip((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-6, None)
    return np.where(iw * ih / area >= min_inside)[0].astype(np.int64)


def page_to_crop(bboxes, table_bbox, clip: bool = True) -> np.ndarray:
    """Shift page coordinates so that the table origin becomes (0, 0)."""
    b = _as_boxes(bboxes).copy()
    t = np.asarray(table_bbox, dtype=np.float32)
    b[:, [0, 2]] -= t[0]
    b[:, [1, 3]] -= t[1]
    if clip:
        w, h = t[2] - t[0], t[3] - t[1]
        b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, w)
        b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, h)
    return b


def make_resize_pad(crop_w: float, crop_h: float, target_w: int, target_h: int) -> dict:
    """Aspect preserving resize of a crop into a (target_w, target_h) canvas.

    The crop is centered; the rest is padding.  Returns the parameters that
    map crop coordinates to model input coordinates and back.
    """
    scale = min(target_w / max(crop_w, 1e-6), target_h / max(crop_h, 1e-6))
    new_w = max(1, int(round(crop_w * scale)))
    new_h = max(1, int(round(crop_h * scale)))
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    return {'scale': float(scale), 'new_w': new_w, 'new_h': new_h,
            'pad_x': int(pad_x), 'pad_y': int(pad_y),
            'target_w': int(target_w), 'target_h': int(target_h)}


def crop_to_input(bboxes_crop, tf: dict) -> np.ndarray:
    b = _as_boxes(bboxes_crop) * tf['scale']
    b[:, [0, 2]] += tf['pad_x']
    b[:, [1, 3]] += tf['pad_y']
    return b


def crop_box_from_bbox(bbox, img_w: int, img_h: int, min_size: int = 8):
    """Integer crop box (x1, y1, x2, y2) in image pixels, or None if too small.

    The box is floored / ceiled and clipped to the image.  Training and
    inference must both build the crop box with this function so the crop
    origin is an integer and the node coordinates match the image pixels.
    """
    x1 = int(np.floor(max(0.0, float(bbox[0]))))
    y1 = int(np.floor(max(0.0, float(bbox[1]))))
    x2 = int(np.ceil(min(float(img_w), float(bbox[2]))))
    y2 = int(np.ceil(min(float(img_h), float(bbox[3]))))
    if x2 - x1 < min_size or y2 - y1 < min_size:
        return None
    return (x1, y1, x2, y2)


def render_crop_canvas(cv_img, crop_box, tf: dict, *, gray=bgr_to_gray) -> np.ndarray:
    """Crop, convert to gray and place the crop on a white (target_h, target_w)
    uint8 canvas following the resize/pad parameters `tf` (make_resize_pad)."""
    x1, y1, x2, y2 = [int(v) for v in crop_box]
    crop = cv_img[y1:y2, x1:x2]
    if crop.ndim == 3:
        crop = gray(crop)
    crop = np.asarray(crop, dtype=np.uint8)
    resize = resize_area if tf['scale'] < 1.0 else resize_linear
    resized = resize(crop, (tf['new_w'], tf['new_h']))
    canvas = np.full((tf['target_h'], tf['target_w']), 255, dtype=np.uint8)
    canvas[tf['pad_y']:tf['pad_y'] + tf['new_h'],
           tf['pad_x']:tf['pad_x'] + tf['new_w']] = resized
    return canvas


def normalize_canvas(canvas: np.ndarray, tf: dict) -> np.ndarray:
    """Min-max normalise to [0, 1] using only the crop region (not the padding)."""
    region = canvas[tf['pad_y']:tf['pad_y'] + tf['new_h'],
                    tf['pad_x']:tf['pad_x'] + tf['new_w']]
    mn, mx = float(region.min()), float(region.max())
    c = canvas.astype(np.float32)
    if mx > mn:
        return np.clip((c - mn) / (mx - mn), 0.0, 1.0)
    return np.zeros_like(c)


# ======================================================================
# Candidate graph
# ======================================================================

def to_bidirectional(pairs) -> np.ndarray:
    """[(i, j), ...] -> (2, 2E) edge_index, pairs first then reversed pairs."""
    if len(pairs) == 0:
        return np.zeros((2, 0), dtype=np.int64)
    fwd = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    return np.concatenate([fwd, fwd[:, ::-1]], axis=0).T.copy()


def _dedup_pairs(pairs) -> list:
    return sorted({(min(i, j), max(i, j)) for i, j in pairs if i != j})


def _band_pairs(b: np.ndarray, axis: str, thr: float, k_side: int) -> list:
    """Neighbours inside the same y band (axis row) or x band (axis col), the
    k_side nearest on each side.  Long range pairs are not generated; the
    decoder reaches them transitively.  Chunked, see fast_ops.band_pairs."""
    return _fast_ops.band_pairs(b, axis, thr, k_side)


def build_candidate_edges(bboxes, mode: str = 'union', k_side: int = 3,
                          band_thr: float = 0.3, max_all: int = 200,
                          vertical_gap: float = 0.3, dist_threshold: float = 5000):
    """Undirected candidate pairs (i < j).

    mode:
      'dir_nn'   the layout model directional nearest neighbour graph
                 (common_util.get_edge_by_directional_nn)
      'row_band' nodes sharing a y band, k_side nearest left and right
      'col_band' nodes sharing an x band, k_side nearest above and below
      'band'     row_band + col_band
      'union'    dir_nn + band
      'all'      every pair (only if N <= max_all, otherwise falls back to union)
    """
    b = _as_boxes(bboxes)
    n = len(b)
    if n < 2:
        return []

    if mode == 'all' and n <= max_all:
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    if mode == 'all':
        mode = 'union'

    pairs = []
    if mode in ('dir_nn', 'union'):
        pairs += _dir_nn_pairs(b, vertical_gap, dist_threshold, k_side)
    if mode in ('row_band', 'band', 'union'):
        pairs += _band_pairs(b, 'row', band_thr, k_side)
    if mode in ('col_band', 'band', 'union'):
        pairs += _band_pairs(b, 'col', band_thr, k_side)
    if mode not in ('dir_nn', 'row_band', 'col_band', 'band', 'union', 'all'):
        raise ValueError(f'unknown candidate mode: {mode}')
    return _dedup_pairs(pairs)


def _dir_nn_pairs(b, vertical_gap, dist_threshold, k_side) -> list:
    from .common_util import get_edge_by_directional_nn
    edge_list, _ = get_edge_by_directional_nn(
        b, dist_threshold=dist_threshold, vertical_gap=vertical_gap)
    return [(int(i), int(j)) for i, j in edge_list]


class _UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


# ======================================================================
# 4. Table specific edge features
# ======================================================================

TABLE_EDGE_FEATURE_NAMES = (
    'y_overlap', 'x_overlap', 'dcx', 'dcy', 'gap_x', 'gap_y',
    'log_h_ratio', 'log_w_ratio',
    'align_left', 'align_right', 'align_cx', 'align_top', 'align_bottom',
    'align_cy', 'log_n_between',
)
TABLE_EDGE_FEATURE_DIM = len(TABLE_EDGE_FEATURE_NAMES)      # 15, with log_n_between


def edge_feature_dim(use_between: bool = True) -> int:
    """Width of table_edge_features: 15, or 14 without log_n_between (the last
    feature, the only one that costs O(E * N))."""
    return TABLE_EDGE_FEATURE_DIM if use_between else TABLE_EDGE_FEATURE_DIM - 1


def _segment_hits(p0, p1, boxes) -> np.ndarray:
    """(E, N) bool: segment p0->p1 intersects box (slab test)."""
    d = p1 - p0
    hit = np.ones((len(p0), len(boxes)), dtype=bool)
    t_in = np.full(hit.shape, -np.inf)
    t_out = np.full(hit.shape, np.inf)
    for a in range(2):
        lo = boxes[None, :, a]
        hi = boxes[None, :, a + 2]
        o = p0[:, a:a + 1]
        da = d[:, a:a + 1]
        flat = np.abs(da) < 1e-6
        safe = np.where(flat, 1.0, da)
        t1 = (lo - o) / safe
        t2 = (hi - o) / safe
        tn = np.minimum(t1, t2)
        tf = np.maximum(t1, t2)
        inside = (o >= lo) & (o <= hi)
        tn = np.where(flat, np.where(inside, -np.inf, np.inf), tn)
        tf = np.where(flat, np.where(inside, np.inf, -np.inf), tf)
        t_in = np.maximum(t_in, tn)
        t_out = np.minimum(t_out, tf)
    hit &= (t_in <= t_out) & (t_out >= 0.0) & (t_in <= 1.0)
    return hit


def table_edge_features(bboxes, edge_index, chunk: int = 512, use_between: bool = True, *,
                        count_between=None) -> np.ndarray:
    """(E, TABLE_EDGE_FEATURE_DIM) float32 features per directed edge.

    use_between=False leaves out the last feature (log_n_between) and returns
    (E, TABLE_EDGE_FEATURE_DIM - 1).  That feature tests every edge segment
    against every node box, so it dominates the time of tables with thousands
    of nodes.

    Lengths are normalised by the median line height so the values do not
    depend on the table scale.  The features are signed (dst minus src), so
    the reverse edge gets the mirrored values.
    """
    b = _as_boxes(bboxes)
    ei = np.asarray(edge_index, dtype=np.int64)
    e = ei.shape[1]
    out = np.zeros((e, edge_feature_dim(use_between)), dtype=np.float32)
    if e == 0 or len(b) == 0:
        return out

    w = np.clip(b[:, 2] - b[:, 0], 1e-3, None)
    h = np.clip(b[:, 3] - b[:, 1], 1e-3, None)
    cx = (b[:, 0] + b[:, 2]) * 0.5
    cy = (b[:, 1] + b[:, 3]) * 0.5
    med_h = float(max(np.median(h), 1.0))
    tol = 0.5 * med_h

    s, d = ei[0], ei[1]
    yov = np.clip(np.minimum(b[s, 3], b[d, 3]) - np.maximum(b[s, 1], b[d, 1]), 0, None)
    xov = np.clip(np.minimum(b[s, 2], b[d, 2]) - np.maximum(b[s, 0], b[d, 0]), 0, None)
    out[:, 0] = yov / np.minimum(h[s], h[d])
    out[:, 1] = xov / np.minimum(w[s], w[d])
    out[:, 2] = (cx[d] - cx[s]) / med_h
    out[:, 3] = (cy[d] - cy[s]) / med_h
    out[:, 4] = np.clip(np.maximum(b[s, 0], b[d, 0]) - np.minimum(b[s, 2], b[d, 2]), 0, None) / med_h
    out[:, 5] = np.clip(np.maximum(b[s, 1], b[d, 1]) - np.minimum(b[s, 3], b[d, 3]), 0, None) / med_h
    out[:, 6] = np.log(h[d] / h[s])
    out[:, 7] = np.log(w[d] / w[s])
    out[:, 8] = np.abs(b[s, 0] - b[d, 0]) < tol
    out[:, 9] = np.abs(b[s, 2] - b[d, 2]) < tol
    out[:, 10] = np.abs(cx[s] - cx[d]) < tol
    out[:, 11] = np.abs(b[s, 1] - b[d, 1]) < tol
    out[:, 12] = np.abs(b[s, 3] - b[d, 3]) < tol
    out[:, 13] = np.abs(cy[s] - cy[d]) < tol

    if not use_between:
        return out
    centers = np.stack([cx, cy], axis=1)
    if count_between is not None:
        out[:, 14] = np.log1p(count_between(b, s, d, centers))
        return out
    for k in range(0, e, chunk):
        sl = slice(k, min(k + chunk, e))
        hit = _segment_hits(centers[s[sl]], centers[d[sl]], b)
        rows = np.arange(hit.shape[0])
        hit[rows, s[sl]] = False
        hit[rows, d[sl]] = False
        out[sl, 14] = np.log1p(hit.sum(axis=1))
    return out


# ----------------------------------------------------------------------
# 4b. Node level features of the layout experiments (verbatim copies of
#     get_directional_margin_features / get_nn_geo_features of
#     CNN4GNNDataset.py, kept identical on purpose).
#     For tables pass the size of the table content (crop after resize, not
#     including the padding) as img_w / img_h of the margin features.
# ----------------------------------------------------------------------



def margin_and_nn_geo_features(bboxes_img: np.ndarray, img_w: int, img_h: int,
                               vertical_gap: float = 0.3):
    """(margin (N, 4), nn_geo (N, 72)) in one pass over the distance matrices."""
    return _fast_ops.margin_and_nn_geo(bboxes_img, img_w, img_h, vertical_gap)


# ======================================================================
# 5. Decoder
# ======================================================================

def _prob_matrix(edge_probs, n_edges) -> np.ndarray:
    """(E, C) float64 edge probabilities, C = 3 (no same_table head) or 4."""
    pr = np.asarray(edge_probs, dtype=np.float64)
    if n_edges == 0:
        return np.zeros((0, pr.shape[1] if pr.ndim == 2 else N_BASE_CHANNELS))
    return pr.reshape(n_edges, -1)


def _avg_link_cluster_sparse(g, pi, pj, psum, pcnt, thr: float) -> np.ndarray:
    """Average linkage over OBSERVED pairs only.

    g is the number of groups; pi < pj, psum and pcnt describe the observed
    group pairs (sum and count of the pair probabilities) in row major order.
    Clusters merge while the best average link is above thr.  Pairs without
    any observed candidate edge never link directly.  Only the observed pairs
    are kept (a dict of neighbours per cluster) and the best pair comes from a
    heap with lazy invalidation, so a merge costs the number of neighbours.
    Memory is O(observed pairs).  Ties are broken by the smallest (i, j) and
    the lower index keeps the merged cluster.
    """
    import heapq
    adj = [dict() for _ in range(g)]
    heap = []
    ver = [0] * g                               # cluster version, -1 means merged away
    for i, j, s, c in zip(np.asarray(pi).tolist(), np.asarray(pj).tolist(),
                          np.asarray(psum, dtype=np.float64).tolist(),
                          np.asarray(pcnt, dtype=np.float64).tolist()):
        ent = [float(s), float(c)]              # shared by (i, j) and (j, i)
        adj[i][j] = ent
        adj[j][i] = ent
        heap.append((-(ent[0] / ent[1]), i, j, 0, 0))
    heapq.heapify(heap)

    label = np.arange(g)
    members = [[k] for k in range(g)]
    while heap:
        neg, i, j, vi, vj = heapq.heappop(heap)
        if ver[i] != vi or ver[j] != vj:
            continue                            # stale entry
        if -neg <= thr:
            break
        del adj[i][j]                           # merge j into i (i < j)
        del adj[j][i]
        ai = adj[i]
        for k, ent_j in adj[j].items():
            del adj[k][j]
            ent_i = ai.get(k)
            if ent_i is None:
                ai[k] = ent_j
                adj[k][i] = ent_j
            else:
                ent_i[0] += ent_j[0]
                ent_i[1] += ent_j[1]
        adj[j] = {}
        ver[j] = -1
        ver[i] += 1
        label[members[j]] = i
        members[i].extend(members[j])
        members[j] = []
        for k, ent in ai.items():
            a, b = (i, k) if i < k else (k, i)
            heapq.heappush(heap, (-(ent[0] / ent[1]), a, b, ver[a], ver[b]))
    _, inv = np.unique(label, return_inverse=True)
    return inv


def _directed_observed(edge_index, pr, n):
    """Observed directed pairs of the symmetric probability matrix without
    building it.  Returns (oi, oj, p) in row major order with p (M, C) equal to
    the mean probability of the edges of the pair (both directions count)."""
    ei = np.asarray(edge_index, dtype=np.int64).reshape(2, -1)
    src = np.concatenate([ei[0], ei[1]])
    dst = np.concatenate([ei[1], ei[0]])
    w = np.concatenate([pr, pr], axis=0)
    uk, inv = np.unique(src * n + dst, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(uk)).astype(np.float64)
    p = np.empty((len(uk), w.shape[1]))
    for c in range(w.shape[1]):
        p[:, c] = np.bincount(inv, weights=w[:, c], minlength=len(uk)) / np.maximum(cnt, 1.0)
    return uk // n, uk % n, p


def axis_diagnostics(cells, edge_index, edge_probs, axis: str = 'col', min_overlap: float = 0.3) -> dict:
    """Facts about the columns (axis='col') or rows (axis='row') of a decoded
    table, to decide how to post process the grid.

    cells      : cells of decode_table (node_ids, row, col, row_span, col_span,
                 bbox [, text]); the bbox unit is free but must be one unit.
    edge_index, edge_probs : the candidate edges and (E, 3) probabilities.
    Returns dict(lines, pairs, merge_candidates):
      lines  : per column (row): n_cells, n_nodes, occupied (indices of the other
               axis, spans included), lo / hi (extent along the axis), text
               (text of its first cell)
      pairs  : for neighbouring lines: obs (observed candidate edges between
               their nodes), possible (node pairs), p_mean / p_max / p_min of the
               channel (same_col or same_row), shared (other axis indices used
               by both = a merge would put two cells in one slot), overlap
               (extent overlap / smaller extent, negative = gap)
      merge_candidates : pairs of any two lines with shared == 0 and
               overlap >= min_overlap (what a column merge rule would look at)
    """
    key = axis
    other = 'row' if axis == 'col' else 'col'
    lo_i, hi_i = (0, 2) if axis == 'col' else (1, 3)
    ch = 2 if axis == 'col' else 1
    if not cells:
        return {'lines': [], 'pairs': [], 'merge_candidates': []}
    n_lines = max(c[key] for c in cells) + 1
    n = max(i for c in cells for i in c['node_ids']) + 1
    line_of = -np.ones(n, dtype=np.int64)
    for c in cells:
        line_of[c['node_ids']] = c[key]
    ei = np.asarray(edge_index, dtype=np.int64).reshape(2, -1)
    pr = _prob_matrix(edge_probs, ei.shape[1])
    ok = (ei[0] != ei[1]) & (ei[0] < n) & (ei[1] < n)
    lo, hi = np.minimum(ei[0], ei[1])[ok], np.maximum(ei[0], ei[1])[ok]
    uk, inv = np.unique(lo * n + hi, return_inverse=True)
    pm = np.bincount(inv, weights=pr[ok, ch]) / np.maximum(np.bincount(inv), 1)
    la, lb = line_of[uk // n], line_of[uk % n]

    lines = []
    for k in range(n_lines):
        cs = [c for c in cells if c[key] == k]
        occ = sorted({t for c in cs for t in range(c[other], c[other] + c[other + '_span'])})
        first = min(cs, key=lambda c: c[other]) if cs else None
        ext = [c for c in cs if c[key + '_span'] == 1] or cs     # a wide cell must not widen the line
        lines.append({
            'index': k, 'n_cells': len(cs), 'n_nodes': int(sum(len(c['node_ids']) for c in cs)),
            'occupied': occ,
            'lo': float(min(c['bbox'][lo_i] for c in ext)) if cs else None,
            'hi': float(max(c['bbox'][hi_i] for c in ext)) if cs else None,
            'text': first.get('text', '') if first else '',
        })

    def stats(k, other):
        a, b = lines[k], lines[other]
        m = ((la == k) & (lb == other)) | ((la == other) & (lb == k))
        p = pm[m]
        width = min(a['hi'] - a['lo'], b['hi'] - b['lo']) if a['n_cells'] and b['n_cells'] else 0.0
        ov = min(a['hi'], b['hi']) - max(a['lo'], b['lo']) if width > 0 else 0.0
        return {'a': k, 'b': other, 'obs': int(m.sum()), 'possible': int(a['n_nodes'] * b['n_nodes']),
                'p_mean': float(p.mean()) if len(p) else None, 'p_max': float(p.max()) if len(p) else None,
                'p_min': float(p.min()) if len(p) else None,
                'shared': len(set(a['occupied']) & set(b['occupied'])),
                'overlap': float(ov / width) if width > 0 else 0.0}

    pairs = [stats(k, k + 1) for k in range(n_lines - 1)]
    cand = []
    for k in range(n_lines):
        for other in range(k + 1, n_lines):
            if not (lines[k]['n_cells'] and lines[other]['n_cells']):
                continue
            s = stats(k, other)
            if s['shared'] == 0 and s['overlap'] >= min_overlap:
                cand.append(s)
    return {'lines': lines, 'pairs': pairs, 'merge_candidates': cand}


def subgraph_edges(keep, edge_index):
    """Restrict a graph to the nodes where keep is True.

    keep       : (N,) bool
    edge_index : (2, E)
    Returns (new_edge_index (2, E'), edge_mask (E,) bool, remap (N,) int64)
    where remap is -1 for dropped nodes.  Edge arrays are restricted with
    edge_array[edge_mask].
    """
    keep = np.asarray(keep, dtype=bool)
    ei = np.asarray(edge_index, dtype=np.int64).reshape(2, -1)
    remap = -np.ones(len(keep), dtype=np.int64)
    remap[keep] = np.arange(int(keep.sum()))
    edge_mask = keep[ei[0]] & keep[ei[1]]
    return remap[ei[:, edge_mask]], edge_mask, remap


def _merge_sparse_columns(lab, row_of, grs, gcs, g_box, obs, min_overlap):
    """Merge column clusters that the candidate graph never compared.

    Two column clusters are merged when
      1. no candidate edge connects any node of one with any node of the other
         (the model never gave a probability for the pair: a node sees only a
         few neighbours per side, so cells of one column that are many rows
         apart are not compared),
      2. no row holds a cell of both (rows covered by the spans included), so
         the merge does not put two cells into one slot, and
      3. their horizontal extents overlap by at least min_overlap of the
         narrower one.
    A pair the model did compare is never touched.  The extent of a cluster
    comes from its cells with column span 1 (a wide cell starting there would
    make it look as wide as the cell), or from all its cells if it has none.

    lab (G,) column cluster of every group; row_of (G,) final row of every
    group; grs (G,) row span; gcs (G,) column span; g_box (G, 4);
    obs (K, K) observed candidate pairs between the column clusters.
    Returns (new labels (G,) numbered 0..K-1, list of (a, b) merged cluster
    labels of the input numbering, b merged into a).
    """
    g = len(lab)
    k_n = int(lab.max()) + 1
    if k_n < 2:
        return lab, []
    obs = np.array(obs, dtype=np.float64)                 # modified while merging
    n_rows = int(max(row_of[k] + grs[k] for k in range(g)))
    occ = np.zeros((k_n, n_rows))
    for k in range(g):
        occ[lab[k], row_of[k]:row_of[k] + grs[k]] = 1.0
    shared = occ @ occ.T                                  # rows used by both clusters
    big = np.inf
    lo1 = np.full(k_n, big)
    hi1 = np.full(k_n, -big)
    lo_a = np.full(k_n, big)
    hi_a = np.full(k_n, -big)
    for k in range(g):
        c = lab[k]
        lo_a[c] = min(lo_a[c], g_box[k, 0])
        hi_a[c] = max(hi_a[c], g_box[k, 2])
        if gcs[k] == 1:
            lo1[c] = min(lo1[c], g_box[k, 0])
            hi1[c] = max(hi1[c], g_box[k, 2])
    alive = np.ones(k_n, dtype=bool)
    parent = np.arange(k_n)
    merges = []
    while True:
        lo = np.where(lo1 <= hi1, lo1, lo_a)
        hi = np.where(lo1 <= hi1, hi1, hi_a)
        width = hi - lo
        wmin = np.minimum(width[:, None], width[None, :])
        ov = (np.minimum(hi[:, None], hi[None, :]) - np.maximum(lo[:, None], lo[None, :])) \
            / np.where(wmin > 0, wmin, 1.0)
        ok = (obs == 0) & (shared == 0) & (wmin > 0) & (ov >= min_overlap)
        ok &= alive[:, None] & alive[None, :]
        ok = np.triu(ok, 1)
        if not ok.any():
            break
        score = np.where(ok, ov, -big)
        a, b = divmod(int(score.argmax()), k_n)           # first of the best overlaps
        merges.append((a, b))
        parent[parent == b] = a
        obs[a, :] += obs[b, :]
        obs[:, a] += obs[:, b]
        shared[a, :] += shared[b, :]                      # a and b share no row: sizes add
        shared[:, a] += shared[:, b]
        lo1[a], hi1[a] = min(lo1[a], lo1[b]), max(hi1[a], hi1[b])
        lo_a[a], hi_a[a] = min(lo_a[a], lo_a[b]), max(hi_a[a], hi_a[b])
        alive[b] = False
    _, new = np.unique(parent[lab], return_inverse=True)
    return new, merges


def _decode_single(bboxes, edge_index, edge_probs, row_span=None, col_span=None,
                   thr_cell: float = 0.5, thr_row: float = 0.5,
                   thr_col: float = 0.5, merge_cols: bool = False,
                   merge_overlap: float = 0.5, trim_empty_cols: bool = False,
                   *, cluster=_avg_link_cluster_sparse, span_median=np.median, cell_groups=None) -> dict:
    """Edge probabilities -> structure of ONE table (see decode_table).

    bboxes     : (N, 4) node boxes in any consistent coordinate system
    edge_index : (2, E) directed or bidirectional candidate edges
    edge_probs : (E, C) probabilities in EDGE_CHANNELS order (C = 3 or 4, the
                 same_table column is not used here)
    row_span / col_span : (N,) predicted spans (>= 1), default 1

    Steps: same_cell links -> cell groups; groups are clustered into start
    rows and start columns by average linkage; clusters are ordered by the
    mean top (left) coordinate; spans enlarge the grid.

    merge_cols : True = column clusters that were never compared by the
    candidate graph are merged when they cannot collide and lie in the same
    horizontal band (see _merge_sparse_columns; merge_overlap is the minimum
    extent overlap).  Off by default so that training metrics stay as they
    were; CNN4GNNTable switches it on.

    Returns dict(cells, n_rows, n_cols, n_conflicts, col_merges).  Each cell is
    dict(node_ids, bbox, row, col, row_span, col_span).  col_merges lists the
    merged column pairs (a, b) as columns before merging.
    """
    b = _as_boxes(bboxes)
    n = len(b)
    if n == 0:
        return {'cells': [], 'n_rows': 0, 'n_cols': 0, 'n_conflicts': 0, 'col_merges': []}
    rs_in = np.ones(n, dtype=np.int64) if row_span is None else np.maximum(np.asarray(row_span, dtype=np.int64), 1)
    cs_in = np.ones(n, dtype=np.int64) if col_span is None else np.maximum(np.asarray(col_span, dtype=np.int64), 1)

    ei = np.asarray(edge_index, dtype=np.int64).reshape(2, -1)
    pr = _prob_matrix(edge_probs, ei.shape[1])
    grouped = None
    if cell_groups is not None:
        grouped = cell_groups(b, ei, pr, rs_in, cs_in, (thr_cell, thr_row, thr_col))
    if grouped is not None:
        grp, labels, g_box, grs, gcs = grouped
        g = len(g_box)
        if merge_cols:
            # Each direction occurs once in the pinned graph. Repeated
            # group pairs add one observation each in np.add.at below.
            gi, gj = grp[ei]
            gcnt = 1.0
    else:
        oi, oj, p = _directed_observed(ei, pr, n)          # observed pairs, no N x N matrix

        # --- cells: union find on same_cell
        uf = _UnionFind(n)
        sel = (oi < oj) & (p[:, 0] > thr_cell)
        for i, j in zip(oi[sel].tolist(), oj[sel].tolist()):
            uf.union(i, j)
        roots = np.array([uf.find(i) for i in range(n)])
        _, grp = np.unique(roots, return_inverse=True)
        g = int(grp.max()) + 1

        # --- rows and columns: clustering of groups on the observed group pairs
        flat = grp[oi] * g + grp[oj]
        uk, inv = np.unique(flat, return_inverse=True)
        gi, gj = uk // g, uk % g
        gcnt = np.bincount(inv, minlength=len(uk)).astype(np.float64)
        upper = gi < gj
        labels = []
        for ch, thr in ((1, thr_row), (2, thr_col)):
            ssum = np.bincount(inv, weights=p[:, ch], minlength=len(uk))
            labels.append(cluster(g, gi[upper], gj[upper],
                                                   ssum[upper], gcnt[upper], thr))

    order_nodes = np.argsort(grp, kind='stable')       # node ids of each group, ascending
    bounds = np.searchsorted(grp[order_nodes], np.arange(g + 1))
    members = [order_nodes[bounds[k]:bounds[k + 1]] for k in range(g)]

    if grouped is None:
        g_box = np.zeros((g, 4))
        for k in range(g):
            m = b[members[k]]
            g_box[k] = [m[:, 0].min(), m[:, 1].min(), m[:, 2].max(), m[:, 3].max()]

    def order(lab, coord):
        k = int(lab.max()) + 1
        mean = np.array([coord[lab == c].mean() for c in range(k)])
        rank = np.empty(k, dtype=np.int64)
        rank[np.argsort(mean, kind='stable')] = np.arange(k)
        return rank[lab]

    row_of = order(labels[0], g_box[:, 1])
    col_of = order(labels[1], g_box[:, 0])
    if grouped is None:
        grs = np.zeros(g, dtype=np.int64)
        gcs = np.zeros(g, dtype=np.int64)
        for k in range(g):
            ids = members[k]
            grs[k] = max(round(float(span_median(rs_in[ids]))), 1)
            gcs[k] = max(round(float(span_median(cs_in[ids]))), 1)

    col_merges = []
    if merge_cols:
        k_n = int(labels[1].max()) + 1
        obs_k = np.zeros((k_n, k_n))
        np.add.at(obs_k, (labels[1][gi], labels[1][gj]), gcnt)   # observed pairs between clusters
        lab2, merged = _merge_sparse_columns(labels[1], row_of, grs, gcs, g_box, obs_k, merge_overlap)
        if merged:
            old_rank = {c: int(col_of[np.where(labels[1] == c)[0][0]]) for c, _ in merged}
            old_rank.update({c: int(col_of[np.where(labels[1] == c)[0][0]]) for _, c in merged})
            col_merges = [(old_rank[a], old_rank[b]) for a, b in merged]
            new_of = order(lab2, g_box[:, 0])
            n_old = int(col_of.max()) + 1
            old_to_new = np.array([new_of[np.where(col_of == r)[0][0]] for r in range(n_old)])
            for k in range(g):                    # a cell keeps the columns it covered
                covered = old_to_new[col_of[k]:min(col_of[k] + gcs[k], n_old)]
                gcs[k] = max(len(set(covered.tolist())), 1)
            col_of = new_of

    cells = []
    for k in range(g):
        ids = members[k]
        cells.append({
            'node_ids': ids.tolist(),
            'bbox': g_box[k].tolist(),
            'row': int(row_of[k]),
            'col': int(col_of[k]),
            'row_span': int(grs[k]),
            'col_span': int(gcs[k]),
        })

    cells, n_rows, n_cols, n_conf = _resolve_grid(cells)
    n_trim, n_ghost = [], []
    if trim_empty_cols:
        cells, n_cols, n_trim = _trim_empty_cols(cells, n_cols)
        cells, n_cols, n_ghost = _drop_header_ghost_cols(cells, n_cols)
    return {'cells': cells, 'n_rows': n_rows, 'n_cols': n_cols,
            'n_conflicts': n_conf, 'col_merges': col_merges, 'trimmed_cols': n_trim,
            'ghost_cols': n_ghost}


def table_reading_order(boxes) -> list:
    """Indices of table boxes in reading order.  Two boxes whose vertical
    extents overlap by more than half of the smaller height are side by side
    (left first), otherwise they are stacked (upper first)."""
    import functools

    def cmp(a, b):
        ba, bb = boxes[a], boxes[b]
        ov = min(ba[3], bb[3]) - max(ba[1], bb[1])
        h = max(min(ba[3] - ba[1], bb[3] - bb[1]), 1e-6)
        k = 0 if ov > 0.5 * h else 1            # 0: x decides, 1: y decides
        return int(ba[k] > bb[k]) - int(ba[k] < bb[k])
    return sorted(range(len(boxes)), key=functools.cmp_to_key(cmp))


def split_nodes_into_tables(bboxes, edge_index, table_probs, thr: float = 0.5,
                            min_nodes: int = 4, *, cluster=_avg_link_cluster_sparse) -> np.ndarray:
    """Table id of every node from the same_table probabilities.

    Average linkage over the observed candidate pairs (the same clustering as
    rows and columns), then every cluster with fewer than min_nodes nodes
    (a caption or a stray line between two tables) joins the nearest cluster
    that has at least min_nodes nodes, so no node is dropped.  If no cluster
    is that large everything is one table.  Table ids are numbered in reading
    order of the table boxes.  Returns (N,) int64."""
    b = _as_boxes(bboxes)
    n = len(b)
    out = np.zeros(n, dtype=np.int64)
    ei = np.asarray(edge_index, dtype=np.int64).reshape(2, -1)
    if n < 2 or ei.shape[1] == 0:
        return out
    p = np.asarray(table_probs, dtype=np.float64).reshape(-1)
    ok = ei[0] != ei[1]
    lo, hi = np.minimum(ei[0], ei[1])[ok], np.maximum(ei[0], ei[1])[ok]
    uk, inv = np.unique(lo * n + hi, return_inverse=True)
    pm = np.bincount(inv, weights=p[ok]) / np.maximum(np.bincount(inv), 1)
    label = cluster(n, uk // n, uk % n, pm, np.ones(len(uk)), thr)
    k = int(label.max()) + 1
    if k == 1:
        return out
    size = np.bincount(label, minlength=k)
    big = np.where(size >= min_nodes)[0]
    if len(big) <= 1:
        return out                      # nothing that is a table next to the main one
    box_of = np.array([[b[label == c, 0].min(), b[label == c, 1].min(),
                        b[label == c, 2].max(), b[label == c, 3].max()] for c in big])
    grp = np.full(n, -1, dtype=np.int64)
    for j, c in enumerate(big):
        grp[label == c] = j
    small = np.where(grp < 0)[0]
    if len(small):
        cx = (b[small, 0] + b[small, 2]) * 0.5
        cy = (b[small, 1] + b[small, 3]) * 0.5
        dx = np.maximum(np.maximum(box_of[None, :, 0] - cx[:, None],
                                   cx[:, None] - box_of[None, :, 2]), 0.0)
        dy = np.maximum(np.maximum(box_of[None, :, 1] - cy[:, None],
                                   cy[:, None] - box_of[None, :, 3]), 0.0)
        grp[small] = (dx * dx + dy * dy).argmin(axis=1)
    boxes = [[b[grp == j, 0].min(), b[grp == j, 1].min(),
              b[grp == j, 2].max(), b[grp == j, 3].max()] for j in range(len(big))]
    rank = np.empty(len(big), dtype=np.int64)
    rank[table_reading_order(boxes)] = np.arange(len(big))
    return rank[grp]


def _table_entry(b, ids, sub: dict) -> dict:
    """One element of decode_table()['tables']."""
    pts = b[ids] if len(ids) else np.zeros((1, 4))
    return {'node_ids': [int(i) for i in ids],
            'bbox': [float(pts[:, 0].min()), float(pts[:, 1].min()),
                     float(pts[:, 2].max()), float(pts[:, 3].max())],
            'cells': sub['cells'], 'n_rows': sub['n_rows'], 'n_cols': sub['n_cols'],
            'n_conflicts': sub['n_conflicts'], 'col_merges': sub.get('col_merges', []),
            'trimmed_cols': sub.get('trimmed_cols', []),
            'ghost_cols': sub.get('ghost_cols', [])}


def decode_table(bboxes, edge_index, edge_probs, row_span=None, col_span=None,
                 thr_cell: float = 0.5, thr_row: float = 0.5,
                 thr_col: float = 0.5, merge_cols: bool = False,
                 merge_overlap: float = 0.5, trim_empty_cols: bool = False,
                 split_tables: bool = False, thr_table: float = 0.5,
                 min_table_nodes: int = 4, *, cluster=_avg_link_cluster_sparse,
                 span_median=np.median, cell_groups=None) -> dict:
    """Edge probabilities -> structure of one or several tables.

    Arguments as in _decode_single.  edge_probs is (E, 3), or (E, 4) with the
    same_table probability as last column.

    split_tables : True = the nodes are first split into tables with the
        same_table probability (split_nodes_into_tables; thr_table and
        min_table_nodes), and every table is decoded on its own, so rows and
        columns never run across two neighbouring tables.  Needs the 4th
        column; with 3 columns, or when only one table is found, the result
        is the same as before.  False = no split (the default, so metrics of
        older runs stay as they were).

    Returns dict(cells, n_rows, n_cols, n_conflicts, col_merges, trimmed_cols,
    ghost_cols, tables, node_table).  tables is a list of dict(node_ids, bbox,
    cells, n_rows, n_cols, n_conflicts, col_merges, trimmed_cols, ghost_cols)
    in reading order, with global node ids; node_table is the (N,) table index
    of every node.  The top level cells, n_rows, n_cols ... are those of the
    table with the most nodes (the only one without a split), the same list
    objects as in tables.
    """
    b = _as_boxes(bboxes)
    n = len(b)
    ei = np.asarray(edge_index, dtype=np.int64).reshape(2, -1)
    pr = _prob_matrix(edge_probs, ei.shape[1])
    kw = dict(thr_cell=thr_cell, thr_row=thr_row, thr_col=thr_col,
              merge_cols=merge_cols, merge_overlap=merge_overlap,
              trim_empty_cols=trim_empty_cols, cluster=cluster, span_median=span_median, cell_groups=cell_groups)
    node_table = None
    if split_tables and n >= 2 and pr.shape[1] > TABLE_CHANNEL:
        node_table = split_nodes_into_tables(b, ei, pr[:, TABLE_CHANNEL],
                                             thr_table, min_table_nodes, cluster=cluster)
        if node_table.max() < 1:
            node_table = None
    if node_table is None:
        res = _decode_single(b, ei, pr, row_span, col_span, **kw)
        res['tables'] = [_table_entry(b, np.arange(n), res)]
        res['node_table'] = np.zeros(n, dtype=np.int64)
        return res

    rs = None if row_span is None else np.asarray(row_span)
    cs = None if col_span is None else np.asarray(col_span)
    tables = []
    for k in range(int(node_table.max()) + 1):
        keep = node_table == k
        ids = np.where(keep)[0]
        ei_sub, emask, _ = subgraph_edges(keep, ei)
        sub = _decode_single(b[ids], ei_sub, pr[emask],
                             None if rs is None else rs[ids],
                             None if cs is None else cs[ids], **kw)
        for c in sub['cells']:
            c['node_ids'] = ids[np.asarray(c['node_ids'], dtype=np.int64)].tolist()
        tables.append(_table_entry(b, ids, sub))
    main = max(tables, key=lambda t: len(t['node_ids']))
    return {'cells': main['cells'], 'n_rows': main['n_rows'], 'n_cols': main['n_cols'],
            'n_conflicts': main['n_conflicts'], 'col_merges': main['col_merges'],
            'trimmed_cols': main['trimmed_cols'], 'ghost_cols': main['ghost_cols'],
            'tables': tables, 'node_table': node_table}


def vote_header_flags(cells: list, cell_prob, thr: float = 0.5, min_cells: int = 3):
    """Row / column voting of the header flags.

    cells     : cells of decode_table (row, col used; a cell belongs to the line of
                its anchor, spans are not weighted).
    cell_prob : (n_cells, 2) mean probability per cell of (column_header, row_header).
    column_header is decided per row, row_header per column: a line with at least
    min_cells cells gets True for all its cells when the mean probability of its
    cells is above thr, otherwise False for all.  Smaller lines keep each cell's own
    decision (prob > thr).  Returns a (n_cells, 2) bool array."""
    p = np.asarray(cell_prob, dtype=np.float64).reshape(len(cells), 2)
    out = p > thr
    for k, key in ((0, 'row'), (1, 'col')):
        lines = {}
        for i, c in enumerate(cells):
            lines.setdefault(c[key], []).append(i)
        for idx in lines.values():
            if len(idx) >= min_cells:
                out[idx, k] = bool(p[idx, k].mean() > thr)
    return out


def _trim_empty_cols(cells: list, n_cols: int):
    """Remove columns that no single column cell lies in.

    A column is empty when no cell with col_span 1 is anchored in it, that is
    when only spanning cells reach into it.  Typical causes: a wide cell whose
    span is one too large (right edge), or a spanning header that started its
    own column cluster because its left edge differs from the columns below
    (a ghost column).  The spanning cells are shortened, the cells to the right
    of a removed column move left.  Returns (cells, n_cols, removed) with
    removed = original column indices; the input cells are not modified."""
    cells = [dict(c) for c in cells]
    orig = list(range(n_cols))
    removed = []
    while n_cols > 1:
        solo = {c['col'] for c in cells if c['col_span'] == 1}
        k = next((k for k in range(n_cols) if k not in solo), None)
        if k is None:
            break
        for c in cells:
            if c['col'] > k:
                c['col'] -= 1
            elif c['col'] + c['col_span'] > k:
                c['col_span'] -= 1
        removed.append(orig.pop(k))
        n_cols -= 1
    return cells, n_cols, sorted(removed)


def _drop_header_ghost_cols(cells: list, n_cols: int, max_ratio: float = 0.1,
                            min_median: int = 8):
    """Remove ghost columns that only hold a group header above the body.

    A group header ('to The Bronx') that sits left of the columns it covers can
    start a column cluster of its own with a single cell and a span of 1.  Such a
    column has (almost) no cells compared with its neighbours (at most max_ratio
    of the median cell count, median >= min_median) and all of its cells lie
    above the first dense row (a row with cells in at least half of the columns).
    The column is removed; its cells move to the next column and span every
    following column whose x center lies under the cell (cell['bbox'], column
    centers from the single column cells of the body).  A move that would
    overlap another cell is not done.  Returns (cells, n_cols, removed) with
    removed = column indices in the numbering at the time of removal."""
    cells = [dict(c) for c in cells]
    removed = []
    while n_cols >= 4:
        cnt = np.zeros(n_cols, dtype=np.int64)
        for c in cells:
            cnt[c['col']] += 1
        med = float(np.median(cnt))
        if med < min_median:
            break
        rows = np.zeros(max(c['row'] + c['row_span'] for c in cells), dtype=np.int64)
        for c in cells:
            rows[c['row']] += 1
        dense = np.where(rows >= 0.5 * n_cols)[0]
        if not len(dense):
            break
        r_body = int(dense[0])
        done = False
        for k in range(n_cols - 1):                      # a ghost needs a column on its right
            if cnt[k] == 0 or cnt[k] > max_ratio * med:
                continue
            mine = [c for c in cells if c['col'] == k]
            if any(c['row'] + c['row_span'] > r_body or c['bbox'] is None for c in mine):
                continue
            xs = {}
            for c in cells:
                if c['col_span'] == 1 and c['row'] >= r_body and c['bbox'] is not None:
                    xs.setdefault(c['col'], []).append(0.5 * (c['bbox'][0] + c['bbox'][2]))
            if any(j not in xs for j in range(k + 1, n_cols)):
                continue
            ctr = {j: float(np.median(v)) for j, v in xs.items()}
            new = []
            for c in cells:
                if c['col'] == k:
                    j, last = k + 1, k + 1
                    while j < n_cols and c['bbox'][0] <= ctr[j] <= c['bbox'][2]:
                        last = j
                        j += 1
                    c = dict(c, col_span=last - k)       # first column right of k .. last
                    c['col'] = k + 1
                new.append(c)
            # remove column k from the shifted result
            out = []
            for c in new:
                if c['col'] > k:
                    c = dict(c, col=c['col'] - 1)
                elif c['col'] + c['col_span'] > k:
                    c = dict(c, col_span=c['col_span'] - 1)
                out.append(c)
            slots = set()
            ok = True
            for c in out:
                for r in range(c['row'], c['row'] + c['row_span']):
                    for j in range(c['col'], c['col'] + c['col_span']):
                        ok = ok and (r, j) not in slots
                        slots.add((r, j))
            if not ok:
                continue
            cells, n_cols, done = out, n_cols - 1, True
            removed.append(k)
            break
        if not done:
            break
    return cells, n_cols, removed


def _resolve_grid(cells: list):
    """Make cells non-overlapping: shrink spans first, then drop conflicts.

    A dropped cell is a duplicate claim of a grid slot (typically a cell that
    the same_cell edges split into two groups).  Its nodes are merged into the
    cell that holds the slot, so no text node disappears from the result; the
    grid itself (rows, columns, spans) is not changed by the merge."""
    n_rows = max((c['row'] + 1 for c in cells), default=0)
    n_cols = max((c['col'] + 1 for c in cells), default=0)
    occupied = {}                   # slot -> kept cell
    kept, conflicts = [], 0
    for c in sorted(cells, key=lambda x: (x['row'], x['col'])):
        r, cc = c['row'], c['col']
        rs, cs = c['row_span'], c['col_span']
        slots = {(r + i, cc + j) for i in range(rs) for j in range(cs)}
        if slots & occupied.keys():
            rs = cs = 1
            slots = {(r, cc)}
        if slots & occupied.keys():
            conflicts += 1
            holder = occupied[(r, cc)]
            holder['node_ids'] = sorted(holder['node_ids'] + c['node_ids'])
            holder['bbox'] = [min(holder['bbox'][0], c['bbox'][0]), min(holder['bbox'][1], c['bbox'][1]),
                              max(holder['bbox'][2], c['bbox'][2]), max(holder['bbox'][3], c['bbox'][3])]
            continue
        c = dict(c, row_span=rs, col_span=cs)
        for sl in slots:
            occupied[sl] = c
        kept.append(c)
        n_rows = max(n_rows, r + rs)
        n_cols = max(n_cols, cc + cs)
    return kept, n_rows, n_cols, conflicts
