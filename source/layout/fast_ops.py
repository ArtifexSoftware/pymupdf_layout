"""Memory bounded versions of the dense pairwise helpers.

Every function gives the same result as the dense original but works on row
chunks of the pairwise matrices, so the peak memory is chunk times N instead
of N times N.  Only numpy is used.
"""
import numpy as np

_INF = np.float32(np.inf)


def _chunks(n, chunk):
    for a in range(0, n, chunk):
        yield a, min(a + chunk, n)


def directional_nn_edges(bbox, dist_threshold, vertical_gap=0.3, chunk=512):
    """Edge list of get_edge_by_directional_nn: for every box the nearest
    neighbour to the left, right, above, below, the second nearest above and
    below, and the y only nearest below.  Returns sorted unique pairs (i, j)
    with i < j and j - i < dist_threshold."""
    b = np.asarray(bbox)
    n = len(b)
    x0, y0, x1, y1 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    cy = (y0 + y1) / 2
    cx = (x0 + x1) / 2
    h = y1 - y0
    lo_g = y0 - h * vertical_gap
    hi_g = y1 + h * vertical_gap
    edges = set()
    for a, e in _chunks(n, chunk):
        r = np.arange(a, e)
        eye = np.zeros((e - a, n), dtype=bool)
        eye[np.arange(e - a), r] = True
        ycf = (cy[None, :] < lo_g[a:e, None]) | (cy[None, :] > hi_g[a:e, None])
        hor = (x0[None, :] - x1[a:e, None]) ** 2 + (y0[None, :] - y0[a:e, None]) ** 2
        ver_y = (y0[None, :] - y1[a:e, None]) ** 2
        ver = (x0[None, :] - x0[a:e, None]) ** 2 + ver_y
        raw = []

        def nearest(dm):
            mn = dm.min(axis=1)
            am = dm.argmin(axis=1)
            ok = mn != np.inf
            for i, j in zip(r[ok].tolist(), am[ok].tolist()):
                raw.append((i, j))
            return am, ok

        nearest(np.where(ycf | eye | (x1[None, :] <= x1[a:e, None]), _INF, hor))
        nearest(np.where(ycf | eye | (x0[None, :] >= x0[a:e, None]), _INF, hor))
        down = np.where(eye | (y1[None, :] <= y1[a:e, None]), _INF, ver)
        am, ok = nearest(down)
        down[np.arange(e - a)[ok], am[ok]] = _INF
        nearest(down)
        del down
        up = np.where(eye | (y0[None, :] >= y0[a:e, None]), _INF, ver)
        am, ok = nearest(up)
        up[np.arange(e - a)[ok], am[ok]] = _INF
        nearest(up)
        del up
        xcf = (cx[None, :] < x0[a:e, None]) | (cx[None, :] > x1[a:e, None])
        nearest(np.where(eye | (y1[None, :] <= y1[a:e, None]) | xcf, _INF, ver_y))
        for i, j in raw:
            edges.add((min(i, j), max(i, j)))
    return sorted(p for p in edges if abs(p[1] - p[0]) < dist_threshold)


def band_pairs(b, axis, thr, k_side, chunk=512):
    """Neighbours inside the same y band (axis row) or x band (axis col), the
    k_side nearest on each side.  Same list and order as the dense version."""
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    n = len(b)
    if n < 2:
        return []
    if axis == 'row':
        lo, hi = b[:, 1], b[:, 3]
        pos = (b[:, 0] + b[:, 2]) * 0.5
    else:
        lo, hi = b[:, 0], b[:, 2]
        pos = (b[:, 1] + b[:, 3]) * 0.5
    size = np.clip(hi - lo, 1e-6, None)
    pairs = []
    for a, e in _chunks(n, chunk):
        ov = np.clip(np.minimum(hi[a:e, None], hi[None, :])
                     - np.maximum(lo[a:e, None], lo[None, :]), 0, None)
        ov = ov / np.minimum(size[a:e, None], size[None, :])
        in_band = ov >= thr
        in_band[np.arange(e - a), np.arange(a, e)] = False
        for r in range(e - a):
            i = a + r
            idx = np.where(in_band[r])[0]
            if len(idx) == 0:
                continue
            d = pos[idx] - pos[i]
            before = idx[d < 0][np.argsort(-d[d < 0])][:k_side]
            after = idx[d >= 0][np.argsort(d[d >= 0])][:k_side]
            for j in list(before) + list(after):
                pairs.append((i, int(j)))
    return pairs


def _edge_geo(si, oi, eps=1e-6):
    """Vectorised edge geometry feature, si and oi are (M, 4), result (M, 18)."""
    f = np.float32
    sw = np.maximum(si[:, 2] - si[:, 0], f(eps))
    sh = np.maximum(si[:, 3] - si[:, 1], f(eps))
    ow = np.maximum(oi[:, 2] - oi[:, 0], f(eps))
    oh = np.maximum(oi[:, 3] - oi[:, 1], f(eps))
    rx1 = np.minimum(si[:, 0], oi[:, 0])
    ry1 = np.minimum(si[:, 1], oi[:, 1])
    rx2 = np.maximum(si[:, 2], oi[:, 2])
    ry2 = np.maximum(si[:, 3], oi[:, 3])
    rw = np.maximum(rx2 - rx1, f(eps))
    rh = np.maximum(ry2 - ry1, f(eps))
    cols = [
        (si[:, 0] - oi[:, 0]) / sw, (si[:, 1] - oi[:, 1]) / sh,
        (oi[:, 0] - si[:, 0]) / ow, (oi[:, 1] - si[:, 1]) / oh,
        np.log(sw / ow), np.log(sh / oh),
        (si[:, 0] - rx1) / sw, (si[:, 1] - ry1) / sh,
        (rx1 - si[:, 0]) / rw, (ry1 - si[:, 1]) / rh,
        np.log(sw / rw), np.log(sh / rh),
        (oi[:, 0] - rx1) / ow, (oi[:, 1] - ry1) / oh,
        (rx1 - oi[:, 0]) / rw, (ry1 - oi[:, 1]) / rh,
        np.log(ow / rw), np.log(oh / rh),
    ]
    g = np.stack(cols, axis=1).astype(np.float32)
    return np.nan_to_num(g, nan=0.0, posinf=1e5, neginf=-1e5)


def margin_and_nn_geo(bboxes_img, img_w, img_h, vertical_gap=0.3, chunk=512):
    """Returns (margin (N, 4), nn_geo (N, 72)).  Both features use the same
    four masked distance matrices, so they are computed in one pass."""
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
    mins = np.empty((4, n), dtype=np.float32)
    args = np.empty((4, n), dtype=np.int64)
    for a, e in _chunks(n, chunk):
        m = e - a
        eye = np.zeros((m, n), dtype=bool)
        eye[np.arange(m), np.arange(a, e)] = True
        ycf = (cy[a:e, None] < lo_g[None, :]) | (cy[a:e, None] > hi_g[None, :])
        hor = (x0[a:e, None] - x1[None, :]) ** 2 + (y0[a:e, None] - y0[None, :]) ** 2
        ver = (x0[a:e, None] - x0[None, :]) ** 2 + (y0[a:e, None] - y1[None, :]) ** 2
        masks = (
            (hor, ycf | eye | (x0[a:e, None] >= x0[None, :])),
            (hor, ycf | eye | (x1[a:e, None] <= x1[None, :])),
            (ver, eye | (y0[a:e, None] >= y0[None, :])),
            (ver, eye | (y1[a:e, None] <= y1[None, :])),
        )
        for k, (dist, mk) in enumerate(masks):
            d = np.where(mk, _INF, dist)
            mins[k, a:e] = d.min(axis=1)
            args[k, a:e] = d.argmin(axis=1)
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
