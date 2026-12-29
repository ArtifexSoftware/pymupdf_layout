"""Native feature extraction and postprocessing for the embedded models."""

import ctypes as ct
from functools import cache
from types import SimpleNamespace

import numpy as np
from .. import _table_ops as tu
from ..inference.ViGraph import ViGraph
from ..inference.ViGraphTable import ViGraphTable
from .bridge import page_library
from .cpu_library import engine


# The graph ABI packs a pair of node IDs into a signed int32.
PAIR_LIMIT = 46340


class Classes(dict):
    """Use Python's Unicode definitions, including non-ASCII digits and spaces."""

    def __missing__(self, key):
        ch = chr(key)
        self[key] = code = (
            13 if ch.isspace() else 11 if ch.isdigit() else 10 if ch.isalnum() else 12
        )
        return code


CLASSES = Classes({ord(ch): i for i, ch in enumerate("•-*+<>()→✓#□■‣◦▪.:※", 14)})


def ptr(array):
    return array.ctypes.data


def boundary_keys(b, ties, k, thr):
    # Only resolve the rows where an equal-distance group straddles k.
    # NumPy's default argsort may reorder ties, even for the same distance.
    for axis in (0, 1):
        sides = ties >> (2 * axis)
        rows = np.flatnonzero(sides & 3)
        if not len(rows):
            continue
        lo, hi = b[:, 1 - axis], b[:, 3 - axis]
        size = np.clip(hi - lo, 1e-6, None)
        pos = (b[:, axis] + b[:, axis + 2]) * 0.5
        for i in rows:
            ov = np.maximum(0, np.minimum(hi[i], hi) - np.maximum(lo[i], lo))
            match = ov / np.minimum(size[i], size) >= thr
            match[i] = False
            ids = np.flatnonzero(match)
            d = pos[ids] - pos[i]
            for side, mask in enumerate([d < 0, d >= 0]):
                if sides[i] & (1 << side):
                    js = ids[mask][np.argsort(np.abs(d[mask]))[:k]]
                    yield np.minimum(i, js) * len(b) + np.maximum(i, js)


class Ops:
    def __init__(self, lib, threads=1):
        self.library = lib
        self.rust = hasattr(lib, "mr_v1_doc_abi")
        self.threads = threads
        p, i, f = ct.c_void_p, ct.c_int, ct.c_float
        signatures = {
            "image": [p, i, i, p],
            "text": [ct.c_char_p, i, i, p],
            "graph": [p, p, i, f, i, i, f, p, p, p, p],
            "cluster": [i, i, p, p, p, p, ct.c_double, p],
            "lines": [i, i, p, p, p, p],
            "groups": [i, i, p, p, p, p, p, p, p, p],
            "gray": [p, i, p],
            "table_edges": [i, i, p, p, p],
            "geometry": [i, p, p, p, f, f, p, p],
        }
        if self.rust:
            for name in ("image", "graph", "lines", "gray"):
                signatures[name].append(i)
            signatures.update(
                neighbors=[i, i, p, i, p], union=[i, i, p, p, p], cells=[i, i] + [p] * 9
            )
        prefix = "mr_v1_doc_" if self.rust else "vg_doc_"
        self.lib = SimpleNamespace()
        for name, args in signatures.items():
            fn = getattr(lib, prefix + name)
            fn.argtypes = args
            fn.restype = i
            setattr(self.lib, name, fn)

    def image(self, src, side=250):
        if src.ndim != 3 or src.shape[2] != 3 or src.dtype != np.uint8:
            raise ValueError("Expected a BGR8 image")
        src = np.ascontiguousarray(src)
        if side not in ((200, 250) if self.rust else (250,)):
            raise ValueError("Invalid model image size")
        y = np.empty((side, side), np.float32)
        if self.lib.image(
            ptr(src), src.shape[1], src.shape[0], ptr(y), *([side] if self.rust else [])
        ):
            raise ValueError("Image dimensions")
        return y

    def text(self, texts):
        # Map all strings at once. Use a separator outside the class range
        # after translation so embedded NULs stay ordinary symbol characters.
        codes = b"".join(t.translate(CLASSES).encode("ascii") + b"\0" for t in texts)
        out = np.empty((len(texts), 42), np.float32)
        if self.lib.text(codes, len(codes), len(texts), ptr(out)):
            raise ValueError("Unexpected character classes or node count")
        return out

    def graph(self, boxes, src, gap, limit, k=0, thr=0.5):
        b = np.ascontiguousarray(boxes, dtype=np.float32).reshape(-1, 4)
        src = np.ascontiguousarray(src, dtype=np.float32).reshape(-1, 4)
        n = len(b)
        if (
            src.shape != b.shape
            or n > PAIR_LIMIT
            or not 0 <= k <= 8
            or (k and thr <= 0)
        ):
            raise ValueError("Unsupported graph")
        keys = np.empty(n * (7 + 4 * k), np.int32)
        ties = np.empty(n, np.uint8)
        dist = np.empty((4, n), np.float32)
        index = np.empty((4, n), np.int32)
        count = self.lib.graph(
            ptr(src),
            ptr(b),
            n,
            gap,
            limit,
            k,
            thr,
            ptr(keys),
            ptr(ties),
            ptr(dist),
            ptr(index),
            *([self.threads] if self.rust else []),
        )
        if count < 0:
            raise ValueError("Graph dimensions")
        keys = keys[:count]
        if ties.any():
            keys = np.concatenate([keys, *boundary_keys(b, ties, k, thr)])
        a, c = np.divmod(np.unique(keys).astype(np.int64), max(n, 1))
        ei = np.empty((2, 2 * len(a)), np.int64)
        ei[0, : len(a)], ei[1, : len(a)] = a, c
        ei[0, len(a) :], ei[1, len(a) :] = c, a
        return ei, dist, index

    def stage2(self, model, bboxes_px, texts, bboxes_src=None):
        b = bboxes_px
        ei, dist, idx = self.graph(
            b,
            b if bboxes_src is None else bboxes_src,
            model.vertical_gap,
            model.max_nodes,
        )
        if self.rust:
            b = np.ascontiguousarray(b, dtype=np.float32).reshape(-1, 4)
            union = np.empty((ei.shape[1], 4), np.float32)
            if self.lib.union(len(b), ei.shape[1], ptr(b), ptr(ei), ptr(union)):
                raise ValueError("Invalid layout edges")
        else:
            u, v = b[ei]
            union = np.empty_like(u)
            np.minimum(u[:, :2], v[:, :2], out=union[:, :2])
            np.maximum(u[:, 2:], v[:, 2:], out=union[:, 2:])
        margin, geo = self.geometry(b, dist, idx, model.img_w, model.img_h)
        return ei, union, self.text(texts), margin, geo

    def neighbors(self, edge_index, n):
        from .._layout_graph import build_node_neighbors

        ei = np.ascontiguousarray(edge_index, np.int64).reshape(2, -1)
        e = ei.shape[1]
        if not self.rust or n > PAIR_LIMIT or e > n * n:
            return build_node_neighbors(ei, n)
        if ei.size and (ei.min() < 0 or ei.max() >= n):
            raise ValueError("Invalid SGC edges")
        width = max(1, int(np.bincount(ei[0]).max())) if e else 1
        if width * n > 2**31 - 1 or width > n:
            return build_node_neighbors(ei, n)
        out = np.empty((n, width), np.int64)
        used = self.lib.neighbors(n, e, ptr(ei), width, ptr(out))
        if used < 1:
            raise ValueError("Invalid SGC neighbors")
        return out[:, :used]

    def cells(self, boxes, edges, probabilities, rs, cs, thresholds):
        # Use the general decoder for custom, asymmetric or repeated
        # edges. The two pinned Table plans use sorted paired directions.
        n, e = len(boxes), edges.shape[1]
        half = e // 2
        if (
            e % 2
            or n > PAIR_LIMIT
            or probabilities.shape != (e, 4)
            or rs.shape != (n,)
            or cs.shape != (n,)
            or not np.array_equal(edges[:, :half], edges[::-1, half:])
        ):
            return None
        a, b = edges[:, :half]
        keys = a * n + b
        if (a >= b).any() or (keys[1:] <= keys[:-1]).any():
            return None
        arrays = [
            np.ascontiguousarray(v)
            for v in (
                boxes,
                edges,
                probabilities,
                np.stack([rs, cs]),
                np.asarray(thresholds, np.float64),
            )
        ]
        if [a.dtype for a in arrays] != [
            np.float32,
            np.int64,
            np.float64,
            np.int64,
            np.float64,
        ]:
            return None
        grp = np.empty(n, np.int32)
        rects = np.empty((n, 4), np.float32)
        labels = np.empty((2, n), np.int64)
        spans = np.empty((2, n), np.int64)
        count = self.lib.cells(
            n, e, *(ptr(a) for a in [*arrays, grp, rects, labels, spans])
        )
        if count < 1:
            raise ValueError("Invalid Table observations")
        return (
            grp,
            labels[:, :count],
            rects[:count].astype(np.float64),
            *spans[:, :count],
        )

    def cluster(self, g, pi, pj, psum, pcnt, thr):
        a, b = (np.ascontiguousarray(x, dtype=np.int32) for x in (pi, pj))
        s, c = (np.ascontiguousarray(x, dtype=np.float64) for x in (psum, pcnt))
        if g < 0 or g > PAIR_LIMIT or not (a.size == b.size == s.size == c.size):
            raise ValueError("Cluster dimensions")
        out = np.empty(g, np.int64)
        if self.lib.cluster(g, a.size, ptr(a), ptr(b), ptr(s), ptr(c), thr, ptr(out)):
            raise ValueError("Invalid sparse links")
        return out


class TableOps:
    def __init__(self, ops):
        self.ops = ops

    normalize_canvas = staticmethod(tu.normalize_canvas)

    def render_crop_canvas(self, image, box, tf):
        return tu.render_crop_canvas(image, box, tf, gray=self.ops.gray)

    def table_edge_features(self, *args, **kwargs):
        return self.ops.table_edge_features(*args, **kwargs)

    def build_candidate_edges(
        self, bboxes, mode, k_side, band_thr, vertical_gap, dist_threshold
    ):
        if mode != "union":
            raise ValueError("Expected the pinned union candidate graph")
        ei, dist, idx = self.ops.graph(
            bboxes, bboxes, vertical_gap, dist_threshold, k_side, band_thr
        )
        self.search = (bboxes, dist, idx)
        # One wrapper per input build. Avoid converting the sorted array to
        # Python tuples and back. The caller checks the truth of this result.
        return (ei,) if ei.size else ()

    @staticmethod
    def to_bidirectional(pairs):
        return pairs[0]

    def text_content_features(self, texts):
        return self.ops.text(texts)

    def margin_and_nn_geo_features(self, bboxes, w, h, gap):
        source, dist, index = self.search
        if source is not bboxes:
            raise ValueError("Table boxes changed during input creation")
        return self.ops.geometry(bboxes, dist, index, w, h)


def span_median(a):
    # Span lengths are int64 values between 1 and 16.
    if len(a) == 1:
        return float(a[0])
    if len(a) == 2:
        return (int(a[0]) + int(a[1])) * 0.5
    return np.median(a)


class NativeTable(ViGraphTable):
    graph_class = TableOps
    ops = None

    def _build_inputs(self, *args, **kwargs):
        # Each table crop has its own graph and neighbor cache.
        return super()._build_inputs(
            *args, ops=self.graph_class(self.ops or OPS), **kwargs
        )

    def decode(self, inputs, outputs):
        if self.diagnose or "flag_logits" not in outputs:
            return super().decode(inputs, outputs)
        ops = self.ops or OPS
        dec, _, _ = self._decode_structure(
            inputs,
            outputs,
            cluster=ops.cluster,
            span_median=span_median,
            cell_groups=ops.cells if ops.rust else None,
        )
        return self._attach_fast_cells(dec, inputs, outputs)


class WindowTableOps(TableOps):
    def render_crop_canvas(self, image, box, tf):
        # 0.2.4 truncates luminance, including on the native path.
        from .. import window_ops

        if self.ops.rust:
            if image.ndim == 2:
                image = np.repeat(image[:, :, None], 3, axis=2)
            return tu.render_crop_canvas(
                image, box, tf, gray=lambda src: self.ops.gray(src, trunc=True)
            )
        return window_ops.render_crop_canvas(image, box, tf)


class WindowTable(NativeTable):
    graph_class = WindowTableOps


class ArrayOps(Ops):
    """Fused replacements for repeated NumPy gathers and reductions."""

    def _node_to_group_lines(self, nodes_pt, group, bboxes_arr):
        local = list(group.get("indicies", []))
        if nodes_pt is None or not local:
            return None
        nodes = np.ascontiguousarray(nodes_pt, dtype=np.float32).reshape(-1, 4)
        lines = np.ascontiguousarray(bboxes_arr[local], dtype=np.float32).reshape(-1, 4)
        best = np.empty(len(nodes), np.int64)
        ok = np.empty(len(nodes), np.bool_)
        if self.lib.lines(
            len(nodes),
            len(lines),
            ptr(nodes),
            ptr(lines),
            ptr(best),
            ptr(ok),
            *([self.threads] if self.rust else []),
        ):
            raise ValueError("Invalid node or line dimensions")
        return best, ok

    def gray(self, image, trunc=False):
        if image.dtype != np.uint8 or image.shape[2:] != (3,):
            raise ValueError("Expected BGR8 crop")
        src = np.ascontiguousarray(image)
        gray = np.empty(src.shape[:2], np.uint8)
        if self.lib.gray(
            ptr(src), gray.size, ptr(gray), *([trunc] if self.rust else [])
        ):
            raise ValueError("Invalid table image")
        return gray

    def geometry(self, b, dist, index, w, h):
        b = np.ascontiguousarray(b, np.float32).reshape(-1, 4)
        n = len(b)
        dist = np.ascontiguousarray(dist, np.float32).reshape(4, n)
        index = np.ascontiguousarray(index, np.int32).reshape(4, n)
        margin = np.empty((n, 4), np.float32)
        geo = np.empty((n, 72), np.float32)
        if self.lib.geometry(
            n, ptr(b), ptr(dist), ptr(index), w, h, ptr(margin), ptr(geo)
        ):
            raise ValueError("Invalid neighbor index")
        ratios = geo.reshape(-1, 6)[:, 4:6]
        np.log(ratios, out=ratios)
        return margin, geo

    def table_edge_features(self, bboxes, edge_index, use_between):
        if use_between:
            return tu.table_edge_features(bboxes, edge_index, use_between=True)
        b = np.ascontiguousarray(bboxes, np.float32).reshape(-1, 4)
        ei = np.ascontiguousarray(edge_index, np.int64).reshape(2, -1)
        out = np.empty((ei.shape[1], 14), np.float32)
        if self.lib.table_edges(len(b), len(out), ptr(b), ptr(ei), ptr(out)):
            raise ValueError("Invalid table edges")
        np.log(out[:, 6:8], out=out[:, 6:8])
        return out

    def groups(
        self, model, node_labels, node_scores, edge_index, edge_labels, bboxes_pt
    ):
        n = len(node_labels)
        nodes = np.ascontiguousarray(node_labels, np.int64).reshape(n)
        ei = np.ascontiguousarray(edge_index, np.int64).reshape(2, -1)
        labels = np.ascontiguousarray(edge_labels, np.int64).reshape(ei.shape[1])
        boxes = np.ascontiguousarray(bboxes_pt, np.float32).reshape(n, 4)
        priority = np.full(11, 2**31 - 1, np.int32)
        for rank, c in enumerate(model.class_priority_list):
            if 0 <= c < 11:
                priority[c] = rank
        membership = np.empty(n, np.int32)
        votes = np.empty((n, 2), np.int32)
        rects = np.empty((n, 4), np.float32)
        count = self.lib.groups(
            n,
            len(labels),
            ptr(ei),
            ptr(labels),
            ptr(nodes),
            ptr(priority),
            ptr(boxes),
            ptr(membership),
            ptr(votes),
            ptr(rects),
        )
        if count < 0:
            raise ValueError("Invalid layout graph")
        members = [[] for _ in range(count)]
        for i, g in enumerate(membership.tolist()):
            members[g].append(i)
        return [
            dict(
                indicies=ids,
                group_class=c,
                group_bbox=box,
                tie_class=tie,
                class_name=model.class_names[c]
                if c < len(model.class_names)
                else str(c),
            )
            for ids, (c, tie), box in zip(
                members, votes[:count].tolist(), rects[:count].tolist(), strict=True
            )
        ]


@cache
def _ops(library, threads):
    return ArrayOps(library, threads)


def page_ops(threads):
    return _ops(page_library() or engine(), threads)


OPS = page_ops(1)


class NativeLayout(ViGraph):
    _table_class = NativeTable
    ops = OPS

    def load_table_model(self, *args, **kwargs):
        tab = super().load_table_model(*args, **kwargs)
        tab.ops = self.ops
        return tab

    def _source_to_image(self, src):
        return self.ops.image(src, self.img_w)

    def _build_stage2_inputs(self, bboxes_px, texts, bboxes_src=None):
        return self.ops.stage2(self, bboxes_px, texts, bboxes_src)

    def _node_to_group_lines(self, nodes_pt, group, bboxes_arr):
        return self.ops._node_to_group_lines(nodes_pt, group, bboxes_arr)

    def _group_nodes(self, *args, **kwargs):
        return self.ops.groups(self, *args, **kwargs)


class WindowLayout(NativeLayout):
    _table_class = WindowTable

    def _source_to_image(self, src):
        if self.ops.rust:
            return super()._source_to_image(src)
        return ViGraph._source_to_image(self, src)

    def _build_stage2_inputs(self, bboxes_px, texts, bboxes_src=None):
        # SGC can exceed the signed int32 pair range. Keep the windowed
        # implementation for oversized graphs and non-FP32 hook inputs.
        if (
            self.ops.rust
            and 0 < len(bboxes_px) <= PAIR_LIMIT
            and bboxes_px.dtype == np.float32
            and (bboxes_src is None or np.asarray(bboxes_src).dtype == np.float32)
        ):
            return super()._build_stage2_inputs(bboxes_px, texts, bboxes_src)
        return ViGraph._build_stage2_inputs(self, bboxes_px, texts, bboxes_src)

    def _build_node_neighbors(self, edge_index, n):
        return self.ops.neighbors(edge_index, n)

    def _group_nodes(
        self, node_labels, node_scores, edge_index, edge_labels, bboxes_pt
    ):
        args = (node_labels, node_scores, edge_index, edge_labels, bboxes_pt)
        if (
            self.ops.rust
            and len(node_labels) <= PAIR_LIMIT
            and len(node_labels) == len(node_scores)
        ):
            return super()._group_nodes(*args)
        return ViGraph._group_nodes(self, *args)
