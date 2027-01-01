"""ViGraph 0.2.4 windowed neighbor search for layout and table features.

The 0.2.3 dense implementations in fast_ops are retained for previous
deployments. Candidate pruning must preserve the original tie ordering.
"""
from functools import partial

import numpy as np

from . import _table_ops as tu
from .common_util import to_gray
from .fast_ops import _INF, _chunks, _edge_geo


def _argmin_first(d, cols):
    """(min, original index of the first minimum) of every row of d, whose
    columns are the original indices cols (any order).  The index is the
    smallest original index among the minima, like argmin on the full row."""
    mn = d.min(axis=1)
    big = np.iinfo(np.int64).max
    am = np.where(d == mn[:, None], cols[None, :], big).min(axis=1)
    return mn, am


def _windowed_nn(q_sorted_rows, key_rows, key_cols_sorted, col_order, lo_w, hi_w, dist_fn,
                 mins, args, k, chunk):
    """Exact masked nearest neighbour where the valid columns of row i lie in
    key_cols_sorted[...] within [key_rows[i] - lo_w[i], key_rows[i] + hi_w[i]]."""
    for a, e in _chunks(len(q_sorted_rows), chunk):
        rows = q_sorted_rows[a:e]
        c0 = np.searchsorted(key_cols_sorted, (key_rows[rows] - lo_w[rows]).min(), 'left')
        c1 = np.searchsorted(key_cols_sorted, (key_rows[rows] + hi_w[rows]).max(), 'right')
        if c1 <= c0:
            mins[k, rows] = _INF
            args[k, rows] = 0
            continue
        cols = col_order[c0:c1]
        mn, am = _argmin_first(dist_fn(rows, cols), cols)
        am[mn == _INF] = 0
        mins[k, rows] = mn
        args[k, rows] = am


def margin_and_nn_geo(bboxes_img, img_w, img_h, vertical_gap=0.3, chunk=64, k_ub=16):
    """Same result as fast_ops.margin_and_nn_geo, without the N x N scan.

    Left / right: a valid neighbour j has cy[i] inside [lo_g[j], hi_g[j]], so
    cy[j] lies in a window around cy[i] (bounded by the largest box height);
    only that window of the cy sorted boxes is scanned.
    Up / down: the distance is at least dy^2 = (y0[i] - y1[j])^2.  An upper
    bound ub[i] is taken from the k_ub nearest boxes in y1 order and in the
    order of their column (x0, then y1), then only
    the boxes with |y1[j] - y0[i]| <= sqrt(ub[i]) are scanned.  Rows without a
    valid neighbour in the first step are scanned in full.
    Ties are broken by the smallest index, as argmin of the dense version."""
    bbox = np.asarray(bboxes_img).astype(np.float32)
    n = len(bbox)
    if n == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0, 72), np.float32)
    if n == 1:
        return np.ones((1, 4), np.float32), np.zeros((1, 72), np.float32)
    x0, y0, x1, y1 = bbox[:, 0], bbox[:, 1], bbox[:, 2], bbox[:, 3]
    cy = (y0 + y1) / 2.0
    h = y1 - y0
    lo_g = y0 - h * vertical_gap
    hi_g = y1 + h * vertical_gap
    mins = np.full((4, n), _INF, dtype=np.float32)
    args = np.zeros((4, n), dtype=np.int64)
    pad = np.float32(1e-3)

    # ---- left / right (k 0, 1): window on cy
    def hor_fn(kdir):
        def f(rows, cols):
            hor = (x0[rows, None] - x1[None, cols]) ** 2 + (y0[rows, None] - y0[None, cols]) ** 2
            ycf = (cy[rows, None] < lo_g[None, cols]) | (cy[rows, None] > hi_g[None, cols])
            eye = rows[:, None] == cols[None, :]
            side = (x0[rows, None] >= x0[None, cols]) if kdir == 0 else (x1[rows, None] <= x1[None, cols])
            return np.where(ycf | eye | side, _INF, hor)
        return f
    o_cy = np.argsort(cy, kind='stable')
    cy_s = cy[o_cy]
    r_lo = float(np.max(cy - lo_g)) + pad          # cy[j] - lo_g[j]
    r_hi = float(np.max(hi_g - cy)) + pad          # hi_g[j] - cy[j]
    w_lo = np.full(n, r_hi, np.float32)            # cy[j] >= cy[i] - r_hi
    w_hi = np.full(n, r_lo, np.float32)            # cy[j] <= cy[i] + r_lo
    for kdir in (0, 1):
        _windowed_nn(o_cy, cy, cy_s, o_cy, w_lo, w_hi, hor_fn(kdir), mins, args, kdir, chunk)

    # ---- up / down (k 2, 3): bound from the nearest boxes in y1 order
    def ver_fn(kdir):
        def f(rows, cols):
            ver = (x0[rows, None] - x0[None, cols]) ** 2 + (y0[rows, None] - y1[None, cols]) ** 2
            eye = rows[:, None] == cols[None, :]
            side = (y0[rows, None] >= y0[None, cols]) if kdir == 2 else (y1[rows, None] <= y1[None, cols])
            return np.where(eye | side, _INF, ver)
        return f
    o_y1 = np.argsort(y1, kind='stable')
    y1_s = y1[o_y1]
    pos = np.searchsorted(y1_s, y0)
    # second candidate list for the bound: same column, near in y (any valid
    # candidate gives a valid bound, so this order only has to be good)
    span = float(y0.max() - y0.min()) + float(y1.max() - y1.min()) + 1.0
    kxy = x0.astype(np.float64) * (4.0 * span) + y1.astype(np.float64)
    o_xy = np.argsort(kxy, kind='stable')
    pos_xy = np.searchsorted(kxy[o_xy], x0.astype(np.float64) * (4.0 * span) + y0.astype(np.float64))
    off = np.arange(-k_ub, k_ub + 1)[None, :]
    win = np.concatenate([o_y1[np.clip(pos[:, None] + off, 0, n - 1)],
                          o_xy[np.clip(pos_xy[:, None] + off, 0, n - 1)]], axis=1)
    for kdir in (2, 3):
        fn = ver_fn(kdir)
        ub = np.full(n, _INF, np.float32)
        for a, e in _chunks(n, 4096):
            rows = np.arange(a, e)
            cols = win[a:e]
            ver = (x0[rows, None] - x0[cols]) ** 2 + (y0[rows, None] - y1[cols]) ** 2
            side = (y0[rows, None] >= y0[cols]) if kdir == 2 else (y1[rows, None] <= y1[cols])
            ub[a:e] = np.where((rows[:, None] == cols) | side, _INF, ver).min(axis=1)
        # rows with a valid neighbour somewhere but none in the window: full scan
        exists = (y0 < y0.max()) if kdir == 2 else (y1 > y1.min())
        s = np.where(np.isfinite(ub), np.sqrt(ub) * np.float32(1.0001) + pad, np.float32(np.inf))
        s = np.where(exists, s, np.float32(0.0))   # no neighbour at all: nothing to scan
        none = ~exists
        q = np.where(exists)[0]
        q = q[np.argsort(y0[q], kind='stable')]
        # rows with an unbounded window go last so they do not widen the others
        q = np.concatenate([q[np.isfinite(s[q])], q[~np.isfinite(s[q])]])
        _windowed_nn(q, y0, y1_s, o_y1, s, s, fn, mins, args, kdir, chunk)
        mins[kdir, none] = _INF
        args[kdir, none] = 0

    margin = np.empty((n, 4), dtype=np.float32)
    for k, norm in enumerate((img_w, img_w, img_h, img_h)):
        r = np.where(mins[k] == _INF, 1.0, np.sqrt(mins[k]) / max(norm, 1.0))
        margin[:, k] = np.clip(r, 0.0, 1.0).astype(np.float32)
    geo = np.zeros((n, 72), dtype=np.float32)
    for k in range(4):
        idx = np.where(mins[k] != _INF)[0]
        if len(idx):
            geo[idx, k * 18:(k + 1) * 18] = _edge_geo(bbox[idx], bbox[args[k, idx]])
    return margin, geo

def _segment_hit_pairs(p0, p1, boxes, e_idx, b_idx):
    """Slab test of segment e_idx[k] against box b_idx[k]; the arithmetic of
    table_util._segment_hits on the pairs only."""
    o_all, d_all = p0[e_idx], (p1 - p0)[e_idx]
    t_in = np.full(len(e_idx), -np.inf)
    t_out = np.full(len(e_idx), np.inf)
    for a in range(2):
        lo = boxes[b_idx, a]
        hi = boxes[b_idx, a + 2]
        o = o_all[:, a]
        da = d_all[:, a]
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
    return (t_in <= t_out) & (t_out >= 0.0) & (t_in <= 1.0)


def n_between(b, s, d, centers, max_pairs=4_000_000):
    """Number of boxes (s and d excluded) crossed by the segment from the
    center of s to the center of d, for every edge; same counts as the dense
    _segment_hits.  A box can only be crossed if it overlaps the bounding box
    of the segment, so only those pairs are tested.  The boxes are sorted on
    the axis that gives fewer candidate pairs."""
    e = len(s)
    out = np.zeros(e, dtype=np.int64)
    if e == 0 or len(b) == 0:
        return out
    p0, p1 = centers[s], centers[d]
    smin = np.minimum(p0, p1)
    smax = np.maximum(p0, p1)
    best = None
    for ax in (0, 1):                       # sort axis with fewer candidates
        order = np.argsort(b[:, ax], kind='stable')
        lo_s = b[order, ax]
        ext = float((b[:, ax + 2] - b[:, ax]).max())
        c0 = np.searchsorted(lo_s, smin[:, ax] - ext, 'left')
        c1 = np.searchsorted(lo_s, smax[:, ax], 'right')
        tot = int(np.maximum(c1 - c0, 0).sum())
        if best is None or tot < best[0]:
            best = (tot, ax, order, c0, c1)
    _, ax, order, c0, c1 = best
    cnt = np.maximum(c1 - c0, 0)
    start = 0
    while start < e:                        # edge chunks with at most max_pairs pairs
        cum = np.cumsum(cnt[start:])
        stop = start + max(1, int(np.searchsorted(cum, max_pairs, 'right')))
        ce = np.arange(start, stop)
        k = cnt[ce]
        e_idx = np.repeat(ce, k)
        off = np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k)
        b_idx = order[np.repeat(c0[ce], k) + off]
        # exact bounding box overlap on both axes, s and d excluded
        keep = ((b[b_idx, 0] <= smax[e_idx, 0]) & (b[b_idx, 2] >= smin[e_idx, 0])
                & (b[b_idx, 1] <= smax[e_idx, 1]) & (b[b_idx, 3] >= smin[e_idx, 1])
                & (b_idx != s[e_idx]) & (b_idx != d[e_idx]))
        e_idx, b_idx = e_idx[keep], b_idx[keep]
        hit = _segment_hit_pairs(p0, p1, b, e_idx, b_idx)
        out[ce] = np.bincount(e_idx[hit] - start, minlength=len(ce))
        start = stop
    return out

_BIG = np.iinfo(np.int64).max


def _first_two(d, cols, need_second):
    """First and second nearest of every row of d (columns = original indices
    cols).  Ties go to the smallest original index, like two argmin passes on
    the full row (the second after the first is set to inf).  -1 = none."""
    m = len(d)
    mn = d.min(axis=1) if d.shape[1] else np.full(m, _INF, d.dtype)
    a1 = np.where(d == mn[:, None], cols[None, :], _BIG).min(axis=1) if d.shape[1] else np.full(m, _BIG)
    ok1 = mn != np.inf
    a1 = np.where(ok1, a1, -1)
    if not need_second:
        return a1, None, mn, None
    d2 = np.where(cols[None, :] == a1[:, None], np.inf, d)
    mn2 = d2.min(axis=1) if d.shape[1] else np.full(m, _INF, d.dtype)
    a2 = np.where(d2 == mn2[:, None], cols[None, :], _BIG).min(axis=1) if d.shape[1] else np.full(m, _BIG)
    a2 = np.where(mn2 != np.inf, a2, -1)
    return a1, a2, mn, mn2


def _window_search(rows_sorted, q_lo, q_hi, key_sorted, key_order, dist_fn, need_second, chunk):
    """Exact search of rows whose valid columns all have key in [q_lo[i],
    q_hi[i]].  rows_sorted: query rows ordered so neighbouring rows have
    neighbouring windows.  Returns (first, second) arrays over all rows."""
    n_all = len(q_lo)
    f1 = np.full(n_all, -1, np.int64)
    f2 = np.full(n_all, -1, np.int64)
    for a, e in _chunks(len(rows_sorted), chunk):
        rows = rows_sorted[a:e]
        c0 = np.searchsorted(key_sorted, q_lo[rows].min(), 'left')
        c1 = np.searchsorted(key_sorted, q_hi[rows].max(), 'right')
        cols = key_order[c0:c1]
        r1, r2, _, _ = _first_two(dist_fn(rows, cols), cols, need_second)
        f1[rows] = r1
        if need_second:
            f2[rows] = r2
    return f1, f2


def directional_nn_edges_array(bbox, dist_threshold, vertical_gap=0.3, chunk=64, k_ub=16):
    """Same edge list as directional_nn_edges_dense (the N x N scan), with
    windows on sorted coordinates.
      left / right : a valid j has cy[j] in [lo_g[i], hi_g[i]] (exact window).
      down_y       : a valid j has cx[j] in [x0[i], x1[i]] (exact window).
      up / down (+ second): the distance is at least (y0[j] - y1[i])^2, so an
                     upper bound from the k_ub nearest boxes in y0 order limits
                     the scan to |y0[j] - y1[i]| <= sqrt(bound)."""
    b = np.asarray(bbox)
    n = len(b)
    if n < 2:
        return np.zeros((0, 2), np.int64)
    x0, y0, x1, y1 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    cy = (y0 + y1) / 2
    cx = (x0 + x1) / 2
    h = y1 - y0
    lo_g = y0 - h * vertical_gap
    hi_g = y1 + h * vertical_gap
    raw = []

    def add(f):
        ok = f >= 0
        raw.append(np.stack([np.arange(n)[ok], f[ok]], 1))

    # ---- right / left
    o_cy = np.argsort(cy, kind='stable')
    cy_s = cy[o_cy]
    q = np.argsort(lo_g, kind='stable')

    def hor_fn(right):
        def f(rows, cols):
            hor = (x0[None, cols] - x1[rows, None]) ** 2 + (y0[None, cols] - y0[rows, None]) ** 2
            ycf = (cy[None, cols] < lo_g[rows, None]) | (cy[None, cols] > hi_g[rows, None])
            eye = rows[:, None] == cols[None, :]
            side = (x1[None, cols] <= x1[rows, None]) if right else (x0[None, cols] >= x0[rows, None])
            return np.where(ycf | eye | side, _INF, hor)
        return f
    for right in (True, False):
        add(_window_search(q, lo_g, hi_g, cy_s, o_cy, hor_fn(right), False, chunk)[0])

    # ---- down_y: nearest below by y only, cx[j] inside [x0[i], x1[i]]
    o_cx = np.argsort(cx, kind='stable')

    def dy_fn(rows, cols):
        ver_y = (y0[None, cols] - y1[rows, None]) ** 2
        xcf = (cx[None, cols] < x0[rows, None]) | (cx[None, cols] > x1[rows, None])
        eye = rows[:, None] == cols[None, :]
        return np.where(eye | (y1[None, cols] <= y1[rows, None]) | xcf, _INF, ver_y)
    add(_window_search(np.argsort(x0, kind='stable'), x0, x1, cx[o_cx], o_cx, dy_fn, False, chunk)[0])

    # ---- down / up with the second nearest
    o_y0 = np.argsort(y0, kind='stable')
    y0_s = y0[o_y0]
    pos = np.searchsorted(y0_s, y1)
    # second candidate list for the bound: same column, near in y (any valid
    # candidate gives a valid bound, so this order only has to be good, not exact)
    span = float(y0.max() - y0.min()) + float(y1.max() - y1.min()) + 1.0
    kxy = x0.astype(np.float64) * (4.0 * span) + y0.astype(np.float64)
    o_xy = np.argsort(kxy, kind='stable')
    pos_xy = np.searchsorted(kxy[o_xy], x0.astype(np.float64) * (4.0 * span) + y1.astype(np.float64))
    for down in (True, False):
        def fn(rows, cols, down=down):
            ver = (x0[None, cols] - x0[rows, None]) ** 2 + (y0[None, cols] - y1[rows, None]) ** 2
            eye = rows[:, None] == cols[None, :]
            side = (y1[None, cols] <= y1[rows, None]) if down else (y0[None, cols] >= y0[rows, None])
            return np.where(eye | side, _INF, ver)
        # bound: second smallest valid distance among the boxes nearest in y0
        # order; rows without two valid ones get a wider window (x4) until
        # the window covers everything
        ub = np.full(n, np.inf)
        todo = np.arange(n)
        k = k_ub
        while len(todo):
            off = np.arange(-k, k + 1)
            cols = np.sort(np.concatenate([o_y0[np.clip(pos[todo, None] + off[None, :], 0, n - 1)],
                                           o_xy[np.clip(pos_xy[todo, None] + off[None, :], 0, n - 1)]],
                                          axis=1), axis=1)
            ver = (x0[cols] - x0[todo, None]) ** 2 + (y0[cols] - y1[todo, None]) ** 2
            side = (y1[cols] <= y1[todo, None]) if down else (y0[cols] >= y0[todo, None])
            dup = np.zeros(cols.shape, dtype=bool)
            dup[:, 1:] = cols[:, 1:] == cols[:, :-1]        # a column counts once
            dloc = np.where((cols == todo[:, None]) | side | dup, _INF, ver)
            u = np.partition(dloc, 1, axis=1)[:, 1]
            ub[todo] = u
            if 2 * k + 1 >= n:
                break
            todo = todo[~np.isfinite(u)]
            k *= 4
        n_valid = ((y1 < y1.max()) if down else (y0 > y0.min()))
        s = np.where(np.isfinite(ub), np.sqrt(ub.astype(np.float64)) * 1.0001 + 1e-3, np.inf)
        lo_q = (y1 - s).astype(np.float64)
        hi_q = (y1 + s).astype(np.float64)
        qrows = np.where(n_valid)[0]
        qrows = qrows[np.argsort(y1[qrows], kind='stable')]
        fin = np.isfinite(s[qrows])
        qrows = np.concatenate([qrows[fin], qrows[~fin]])
        f1, f2 = _window_search(qrows, lo_q, hi_q, y0_s, o_y0, fn, True, chunk)
        add(f1)
        add(f2)

    allp = np.concatenate(raw, 0)
    lo, hi = np.minimum(allp[:, 0], allp[:, 1]), np.maximum(allp[:, 0], allp[:, 1])
    keep = ((hi - lo) < dist_threshold) & (lo != hi)
    u = np.unique(lo[keep] * n + hi[keep])
    return np.stack([u // n, u % n], 1)


def directional_nn_edges(bbox, dist_threshold, vertical_gap=0.3):
    """List form of directional_nn_edges_array: sorted unique (i, j), i < j,
    the same list as directional_nn_edges_dense."""
    return [tuple(p) for p in directional_nn_edges_array(bbox, dist_threshold, vertical_gap).tolist()]


def band_pairs_array(b, axis, thr, k_side, chunk=64):
    """Same pair set as band_pairs_dense: nodes whose extents on the band
    axis overlap by at least thr of the smaller one, the k_side nearest on
    each side.  Only the window of boxes whose extent can overlap is scanned,
    and the k nearest are taken with a vectorised sort.  A row with a tie in
    the distance across the k-th place is redone like the dense version
    (np.argsort on its band), so the choice among equal distances is the same."""
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    n = len(b)
    if n < 2:
        return np.zeros((0, 2), np.int64)
    if axis == 'row':
        lo, hi = b[:, 1], b[:, 3]
        pos = (b[:, 0] + b[:, 2]) * 0.5
    else:
        lo, hi = b[:, 0], b[:, 2]
        pos = (b[:, 1] + b[:, 3]) * 0.5
    size = np.clip(hi - lo, 1e-6, None)
    o = np.argsort(lo, kind='stable')
    lo_s = lo[o]
    ext = float(size.max())
    out = []
    q = o                                   # query rows in lo order
    for a, e in _chunks(n, chunk):
        rows = q[a:e]
        c0 = np.searchsorted(lo_s, lo[rows].min() - ext, 'left')
        c1 = np.searchsorted(lo_s, hi[rows].max(), 'right')
        cols = o[c0:c1]
        ov = np.clip(np.minimum(hi[rows, None], hi[None, cols])
                     - np.maximum(lo[rows, None], lo[None, cols]), 0, None)
        ov = ov / np.minimum(size[rows, None], size[None, cols])
        in_band = (ov >= thr) & (rows[:, None] != cols[None, :])
        d = pos[None, cols] - pos[rows, None]
        ordc = np.argsort(cols, kind='stable')          # columns in index order
        cols_c = cols[ordc]
        for before in (True, False):
            side = (d < 0) if before else (d >= 0)
            key = np.where(in_band & side, -d if before else d, np.inf)[:, ordc]
            srt = np.argsort(key, axis=1, kind='stable')[:, :k_side + 1]
            kk = np.take_along_axis(key, srt, axis=1)
            jj = cols_c[srt[:, :k_side]]
            ok = np.isfinite(kk[:, :k_side])
            # a tie across the k-th place: the original picks with np.argsort
            # (quicksort) on the band of the row, so that row is redone that way
            tie = np.zeros(len(rows), dtype=bool)
            if kk.shape[1] > k_side:
                tie = np.isfinite(kk[:, k_side]) & (kk[:, k_side - 1] == kk[:, k_side])
            ri = np.broadcast_to(rows[:, None], jj.shape)
            keep = ok & ~tie[:, None]
            out.append(np.stack([ri[keep], jj[keep]], 1))
            for r in np.where(tie)[0]:
                i = int(rows[r])
                idx = cols_c[np.isfinite(key[r])]          # band of the row, index order
                dd = pos[idx] - pos[i]
                sel = idx[np.argsort(-dd)][:k_side] if before else idx[np.argsort(dd)][:k_side]
                out.append(np.stack([np.full(len(sel), i), sel], 1))
    return np.concatenate(out, 0).astype(np.int64) if out else np.zeros((0, 2), np.int64)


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
    b = tu._as_boxes(bboxes)
    n = len(b)
    if n < 2:
        return []

    if mode == 'all' and n <= max_all:
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    if mode == 'all':
        mode = 'union'

    if mode not in ('dir_nn', 'row_band', 'col_band', 'band', 'union', 'all'):
        raise ValueError(f'unknown candidate mode: {mode}')
    # numpy arrays all the way; the result is the list of _dedup_pairs
    parts = [np.zeros((0, 2), np.int64)]
    if mode in ('dir_nn', 'union'):
        parts.append(directional_nn_edges_array(b, dist_threshold, vertical_gap))
    if mode in ('row_band', 'band', 'union'):
        parts.append(band_pairs_array(b, 'row', band_thr, k_side))
    if mode in ('col_band', 'band', 'union'):
        parts.append(band_pairs_array(b, 'col', band_thr, k_side))
    p = np.concatenate(parts, 0).astype(np.int64)
    lo, hi = np.minimum(p[:, 0], p[:, 1]), np.maximum(p[:, 0], p[:, 1])
    keep = lo != hi
    u = np.unique(lo[keep] * n + hi[keep])
    return [tuple(x) for x in np.stack([u // n, u % n], 1).tolist()]



def render_crop_canvas(crop, box, tf):
    # This version truncates floating-point BGR luminance even though
    # the table model and YAML are identical to the previous release.
    if crop.ndim == 2:
        crop = np.repeat(crop[:, :, None], 3, axis=2)
    return tu.render_crop_canvas(crop, box, tf, gray=to_gray)


normalize_canvas = tu.normalize_canvas
to_bidirectional = tu.to_bidirectional
text_content_features = tu.text_content_features
table_edge_features = partial(tu.table_edge_features, count_between=n_between)
margin_and_nn_geo_features = margin_and_nn_geo
