"""Build model inputs and decode numeric table structure without PDF objects."""

import time
import numpy as np

from . import _table_ops as tu


class TableGraph:
    """The caller supplies crop and node callbacks in page units."""

    def _build_inputs(self, table_bbox, s, page_px, get_nodes, get_crop, *, ops=None):
        """Shared part of build_inputs and build_inputs_from_nodes.

        s        : pixels per page unit.
        page_px  : (width, height) of the page in pixels.
        get_nodes: () -> (boxes (N, 4) in page units, list of N texts).
        get_crop : (box) -> BGR or grayscale crop of the box (integer pixels).
        Returns None if the crop is too small or fewer than 2 nodes lie in it,
        else a dict with feed (model inputs), bboxes (input pixels), nodes_pt,
        texts, tf and box."""
        tm = {}
        t0 = time.perf_counter()

        def tick(name):
            nonlocal t0
            now = time.perf_counter()
            tm[name] = now - t0
            t0 = now

        pw, ph = page_px
        box = tu.crop_box_from_bbox([v * s for v in table_bbox], int(round(pw)), int(round(ph)))
        if box is None:
            return None
        boxes_pt, texts_all, directions = get_nodes()
        boxes_px = boxes_pt * s
        keep = tu.select_nodes_in_table(boxes_px, box, self.min_inside)
        tick('nodes')
        if len(keep) < 2:
            return None
        crop_w, crop_h = box[2] - box[0], box[3] - box[1]
        nodes = tu.page_to_crop(boxes_px[keep], box, clip=True)
        texts = [texts_all[i] for i in keep]
        win, hin = self.image_size
        tf = tu.make_resize_pad(crop_w, crop_h, win, hin)
        bboxes = tu.crop_to_input(nodes, tf)

        if ops is None:
            ops = self.table_ops
        canvas = ops.render_crop_canvas(get_crop(box), (0, 0, crop_w, crop_h), tf)
        img = ops.normalize_canvas(canvas, tf)[None, None].astype(np.float32)
        tick('render')

        pairs = ops.build_candidate_edges(
            bboxes, mode=self.candidate_mode, k_side=self.k_side, band_thr=self.band_thr,
            vertical_gap=self.vertical_gap, dist_threshold=self.max_nodes)
        tick('cand_edges')
        if not pairs:
            return None
        edge_index = ops.to_bidirectional(pairs).astype(np.int64)
        vals = {
            'image': img,
            'bboxes': bboxes.astype(np.float32),
            'edge_index': edge_index,
            'text_patterns': ops.text_content_features(texts),
        }
        tick('text_feat')
        vals['edge_feat'] = ops.table_edge_features(
            bboxes, edge_index, use_between=self.edge_use_between).astype(np.float32)
        tick('edge_feat')
        want_margin = 'margin_features' in self.input_names
        want_geo = 'nn_geo_features' in self.input_names
        if want_margin or want_geo:      # both use the same distance matrices
            margin, geo = ops.margin_and_nn_geo_features(
                bboxes, tf['new_w'], tf['new_h'], self.vertical_gap)
            if want_margin:
                vals['margin_features'] = margin.astype(np.float32)
            if want_geo:
                vals['nn_geo_features'] = geo.astype(np.float32)
            tick('margin')
        return {'feed': {k: vals[k] for k in self.input_names}, 'bboxes': bboxes,
                'nodes_pt': boxes_pt[keep], 'texts': texts, 'tf': tf, 'box': box,
                'directions': [directions.get(i) for i in keep] if directions else None,
                'edge_index': edge_index, 'timing': tm}

    # ------------------------------------------------------------------
    # prediction
    # ------------------------------------------------------------------

    def run(self, feed):
        """Run the table session and return its output arrays by name."""
        out = self.session.run(self.output_names, feed)
        return dict(zip(self.output_names, out))

    def _decode_structure(self, inputs, outputs, **kernels):
        """Decode table, cell and span indices without decorating the result."""
        bboxes, ei = inputs['bboxes'], inputs['edge_index']
        probs = 1.0 / (1.0 + np.exp(-outputs['edge_logits']))
        span = outputs['span_logits'].argmax(axis=-1) + 1
        dec = tu.decode_table(bboxes, ei, probs, row_span=span[:, 0], col_span=span[:, 1],
                              thr_cell=self.thr[0], thr_row=self.thr[1], thr_col=self.thr[2],
                              merge_cols=self.merge_cols, merge_overlap=self.col_merge_overlap,
                              trim_empty_cols=self.trim_cols, split_tables=self.split_tables,
                              thr_table=self.thr_table, min_table_nodes=self.min_table_nodes, **kernels)
        return dec, probs, span
