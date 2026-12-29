"""Text, geometry and image helpers used by the layout and table models."""
import os

import numpy as np
from typing import List, Dict


def layout_threads(intra_threads=0):
    if not intra_threads:
        available = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        intra_threads = int(os.environ.get("PYMUPDF_LAYOUT_THREADS", min(8, available)))
    if intra_threads < 0:
        raise ValueError("PYMUPDF_LAYOUT_THREADS must be non-negative")
    return intra_threads


def session_options(intra_threads=0):
    # Legacy research providers import this function before creating sessions.
    try:
        from ._native._research import session_options as options
    except ModuleNotFoundError as exc:
        if exc.name != f"{__package__}._native._research":
            raise
        raise RuntimeError("This MuPack distribution has no ORT session options") from None

    return options(intra_threads)


def get_edge_by_directional_nn(bbox: np.ndarray, dist_threshold: int, vertical_gap: float = 0.3):
    """Return sorted neighbour pairs using O(chunk * N) temporary storage."""
    from .fast_ops import directional_nn_edges
    if len(bbox) == 0:
        return [], {}
    return directional_nn_edges(bbox, dist_threshold, vertical_gap), {}


def get_text_pattern(text, text_pattern=None, return_vector=True):
    max_len = 40
    symbols = ['•', '-', '*', '+', '<', '>', '(', ')', '→', '✓', '#', '□', '■', '‣', '◦', '▪', '.', ':', '※', '']
    if text_pattern is None:
        pattern = ''
        for c in text:
            if c in symbols:
                pattern += c
            elif c.isspace():
                pattern += 'W'
            elif c.isdigit():
                pattern += 'D'
            elif not c.isalnum():
                pattern += 'S'
            else:
                pattern += 'C'

        compressed_pattern = ''
        prev_c = ''
        prev_repeat = 1
        for c_idx, c in enumerate(pattern):
            if c_idx == 0:
                compressed_pattern += c
            else:
                if prev_c == c:
                    prev_repeat += 1
                    continue
                else:
                    compressed_pattern += str(prev_repeat)
                    compressed_pattern += c
                    prev_repeat = 1
            prev_c = c
        if prev_c != '':
            compressed_pattern += str(prev_repeat)
        text_pattern = compressed_pattern

    if return_vector:
        vector = []
        for c in text_pattern:
            if c.isdigit():
                vector.append(int(c))
            elif c == 'C':
                vector.append(10)
            elif c == 'D':
                vector.append(11)
            elif c == 'S':
                vector.append(12)
            elif c == 'W':
                vector.append(13)
            elif c in symbols:
                vector.append(14 + symbols.index(c))
            else:
                raise Exception(f'Invalid pattern character: {c}')
        encoded = [format(v, '02o') for v in vector]
        encoded_vector = [0.0] * max_len
        cur_idx = 0
        for code in encoded:
            for c in code:
                encoded_vector[cur_idx] = int(c) / 8
                cur_idx += 1
                if cur_idx >= len(encoded_vector):
                    break
            if cur_idx >= len(encoded_vector):
                break
        return encoded_vector
    else:
        return text_pattern


def _make_union_find(num_nodes: int) -> np.ndarray:
    """Initialize Union-Find parent array where each node is its own root."""
    return np.arange(num_nodes, dtype=np.int64)


def _find(parent: np.ndarray, x: int) -> int:
    """Find root with path compression."""
    while parent[x] != x:
        parent[x] = parent[parent[x]]  # path halving
        x = parent[x]
    return x


def _union(parent: np.ndarray, x: int, y: int) -> None:
    """Union two sets by linking their roots."""
    rx, ry = _find(parent, x), _find(parent, y)
    if rx != ry:
        parent[rx] = ry


def graph_connected_components(num_nodes: int, rows: np.ndarray, cols: np.ndarray):
    """
    Find connected components via Union-Find.

    Returns:
        labels : (N,) array where labels[i] is the component id of node i
        n_components : total number of components
    """
    parent = _make_union_find(num_nodes)

    for x, y in zip(rows.tolist(), cols.tolist()):
        _union(parent, x, y)

    # Normalize roots so labels are contiguous 0-based integers
    root_to_comp = {}
    labels = np.empty(num_nodes, dtype=np.int64)
    for i in range(num_nodes):
        root = _find(parent, i)
        if root not in root_to_comp:
            root_to_comp[root] = len(root_to_comp)
        labels[i] = root_to_comp[root]

    return labels, len(root_to_comp)


def group_node_by_edge(
        node_cls: np.ndarray,
        node_score: np.ndarray,
        edge_index: np.ndarray,
        edge_labels: np.ndarray,
        bboxes: List[List[float]],
        label_priority_list: List[int],
) -> List[Dict]:
    """Group nodes using the predicted directed edges, without a dense adjacency matrix."""
    num_nodes = len(node_cls)

    if len(bboxes) != num_nodes or len(node_score) != num_nodes:
        raise ValueError("bboxes and node_score must have the same length as node_cls.")

    bboxes_arr = np.array(bboxes, dtype=np.float32)  # (N, 4)

    # Neighbour pairs are unique and emitted in both directions. Keep the
    # former upper-triangle decision even when the two predictions disagree.
    src, dst = edge_index
    use = (src < dst) & (edge_labels != 0)
    labels, n_components = graph_connected_components(num_nodes, src[use], dst[use])

    # Build priority lookup array: priority_lookup[cls_id] = priority index.
    # Lower index = higher priority. Classes not in the list get inf.
    max_cls = int(node_cls.max()) + 1 if num_nodes > 0 else 0
    lookup_size = max(max_cls, len(label_priority_list) + 1)
    priority_lookup = np.full(lookup_size, fill_value=np.inf)
    for priority, cls_id in enumerate(label_priority_list):
        if cls_id < lookup_size:
            priority_lookup[cls_id] = priority

    # ------------------------------------------------------------------ #
    # 3. Process each connected component
    # ------------------------------------------------------------------ #
    groups = []

    for comp_id in range(n_components):
        # tie_class is reset per group so each group tracks its own tie state
        tie_class = -1

        mask = labels == comp_id  # (N,) boolean mask
        indices = np.where(mask)[0].tolist()  # sorted node indices

        # Majority vote
        comp_cls = node_cls[mask]  # (M,)
        counts = np.bincount(comp_cls, minlength=int(comp_cls.max()) + 1)
        max_count = counts.max()
        tied = np.where(counts == max_count)[0]  # class ids with highest count

        if len(tied) == 1:
            group_class = int(tied[0])
        else:
            # Tie-break: pick class with highest priority in label_priority_list
            tied_priorities = priority_lookup[tied]
            best = tied[np.argmin(tied_priorities)]
            group_class = int(best)
            tie_class = group_class

        # Bounding box (vectorized)
        if len(indices) == 0:
            group_bbox = [0.0, 0.0, 0.0, 0.0]
        else:
            comp_bboxes = bboxes_arr[mask]  # (M, 4)
            x1 = float(comp_bboxes[:, 0].min())
            y1 = float(comp_bboxes[:, 1].min())
            x2 = float(comp_bboxes[:, 2].max())
            y2 = float(comp_bboxes[:, 3].max())
            group_bbox = [x1, y1, x2, y2]

        groups.append({
            'indicies': indices,
            'group_class': group_class,
            'group_bbox': group_bbox,
            'tie_class': tie_class,
        })

    return groups


def resize_image(image: np.ndarray, new_size: tuple) -> np.ndarray:
    """
    Resize an image using bilinear interpolation with numpy (vectorized).
    The layout model uses floating-point interpolation and truncates to uint8.

    Parameters
    ----------
    image : np.ndarray
        Input image (H, W) or (H, W, C).
    new_size : tuple
        (new_width, new_height)

    Returns
    -------
    np.ndarray
        Resized image.
    """
    h, w = image.shape[:2]
    new_w, new_h = new_size

    # Generate grid of coordinates in output image
    x = (np.arange(new_w) + 0.5) * (w / new_w) - 0.5
    y = (np.arange(new_h) + 0.5) * (h / new_h) - 0.5

    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)

    dx = (x - x0)[None, :]  # shape (1, new_w)
    dy = (y - y0)[:, None]  # shape (new_h, 1)

    # Clip to valid range
    x0 = np.clip(x0, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)

    if image.ndim == 3:
        # Expand dimensions for broadcasting
        Ia = image[y0[:, None], x0[None, :]]  # top-left
        Ib = image[y0[:, None], x1[None, :]]  # top-right
        Ic = image[y1[:, None], x0[None, :]]  # bottom-left
        Id = image[y1[:, None], x1[None, :]]  # bottom-right
    else:
        Ia = image[np.ix_(y0, x0)]
        Ib = image[np.ix_(y0, x1)]
        Ic = image[np.ix_(y1, x0)]
        Id = image[np.ix_(y1, x1)]

    # Bilinear interpolation
    wa = (1 - dx) * (1 - dy)
    wb = dx * (1 - dy)
    wc = (1 - dx) * dy
    wd = dx * dy

    out = (wa[..., None] * Ia + wb[..., None] * Ib +
           wc[..., None] * Ic + wd[..., None] * Id) if image.ndim == 3 else \
        (wa * Ia + wb * Ib + wc * Ic + wd * Id)

    return np.clip(out, 0, 255).astype(image.dtype)


def to_gray(image: np.ndarray) -> np.ndarray:
    """
    Convert a BGR image to grayscale using numpy only.
    The layout model truncates the weighted sum to uint8.

    Parameters
    ----------
    image : np.ndarray
        Input image in BGR format, shape (H, W, 3).

    Returns
    -------
    np.ndarray
        Grayscale image, shape (H, W).
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Input must be a BGR image with shape (H, W, 3).")

    # Extract B, G, R channels
    B = image[:, :, 0].astype(np.float32)
    G = image[:, :, 1].astype(np.float32)
    R = image[:, :, 2].astype(np.float32)

    # Apply standard BGR ¡æ Gray conversion formula
    gray = 0.114 * B + 0.587 * G + 0.299 * R

    # Clip to valid range and convert back to uint8
    return np.clip(gray, 0, 255).astype(np.uint8)
