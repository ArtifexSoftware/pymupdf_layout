"""PDF page nodes and compatibility exports for the runtime table operations."""

from __future__ import annotations

import numpy as np

from ._table_ops import (
    text_content_features as text_content_features,
    _as_boxes as _as_boxes,
    select_nodes_in_table as select_nodes_in_table,
    page_to_crop as page_to_crop,
    make_resize_pad as make_resize_pad,
    crop_to_input as crop_to_input,
    crop_box_from_bbox as crop_box_from_bbox,
    render_crop_canvas as render_crop_canvas,
    normalize_canvas as normalize_canvas,
    to_bidirectional as to_bidirectional,
    _dedup_pairs as _dedup_pairs,
    _band_pairs as _band_pairs,
    build_candidate_edges as build_candidate_edges,
    _dir_nn_pairs as _dir_nn_pairs,
    _UnionFind as _UnionFind,
    edge_feature_dim as edge_feature_dim,
    _segment_hits as _segment_hits,
    table_edge_features as table_edge_features,
    margin_and_nn_geo_features as margin_and_nn_geo_features,
    _prob_matrix as _prob_matrix,
    _avg_link_cluster_sparse as _avg_link_cluster_sparse,
    _directed_observed as _directed_observed,
    axis_diagnostics as axis_diagnostics,
    subgraph_edges as subgraph_edges,
    _merge_sparse_columns as _merge_sparse_columns,
    _decode_single as _decode_single,
    table_reading_order as table_reading_order,
    split_nodes_into_tables as split_nodes_into_tables,
    _table_entry as _table_entry,
    decode_table as decode_table,
    vote_header_flags as vote_header_flags,
    _trim_empty_cols as _trim_empty_cols,
    _drop_header_ghost_cols as _drop_header_ghost_cols,
    _resolve_grid as _resolve_grid,
    EDGE_CHANNELS as EDGE_CHANNELS,
    N_BASE_CHANNELS as N_BASE_CHANNELS,
    TABLE_CHANNEL as TABLE_CHANNEL,
    TABLE_INPUT_DEFAULTS as TABLE_INPUT_DEFAULTS,
    TABLE_EDGE_FEATURE_NAMES as TABLE_EDGE_FEATURE_NAMES,
    TABLE_EDGE_FEATURE_DIM as TABLE_EDGE_FEATURE_DIM,
    bgr_to_gray as bgr_to_gray,
    resize_area as resize_area,
    resize_linear as resize_linear,
)


def page_text_nodes(page, granularity: str = 'line', *, with_directions=False):
    """Text nodes of a pymupdf page: (boxes (N, 4) float32 in page points,
    texts).  granularity is word, span or line.  Empty and degenerate boxes
    are dropped.  The page rotation must already be removed by the caller.

    Training (dataset) and inference both use this function."""
    try:
        import pymupdf
    except ImportError:             # older package name
        import fitz as pymupdf
    raw = []
    rotated = getattr(page, 'directions', {}) if with_directions else {}
    if granularity == 'word':
        for w in page.get_text('words'):
            raw.append((w[:4], w[4], rotated.get(w[5:7]) if rotated else None))
    else:
        d = page.get_text('dict', flags=pymupdf.TEXT_PRESERVE_WHITESPACE)
        for block in d.get('blocks', []):
            if block.get('type') != 0:
                continue
            for line in block.get('lines', []):
                if granularity == 'line':
                    raw.append((line.get('bbox'),
                                ''.join(sp.get('text', '') for sp in line.get('spans', [])), line.get('dir')))
                else:
                    for sp in line.get('spans', []):
                        raw.append((sp.get('bbox'), sp.get('text', ''), line.get('dir')))
    boxes, texts, directions = [], [], {}
    for bb, text, direction in raw:
        if bb is None or len(bb) != 4 or not text.strip():
            continue
        x1, y1, x2, y2 = bb
        if x2 > x1 and y2 > y1:
            if direction and direction != (1, 0):
                directions[len(boxes)] = direction
            boxes.append([x1, y1, x2, y2])
            texts.append(text)
    result = np.asarray(boxes, dtype=np.float32).reshape(-1, 4), texts
    return (*result, directions) if with_directions else result
