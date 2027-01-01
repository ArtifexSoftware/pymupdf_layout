"""Session calls, input graphs and numeric layout decoding for both ViGraph versions."""

import numpy as np

from . import fast_ops
from .common_util import get_text_pattern, group_node_by_edge


def _get_directional_margin_features(bboxes_img, img_w, img_h,
                                     vertical_gap=0.3):
    """4 directional nearest neighbour margin features, (N, 4) float32,
    normalised by page size, 1.0 when no neighbour exists in a direction."""
    return fast_ops.margin_and_nn_geo(bboxes_img, img_w, img_h, vertical_gap)[0]


def _get_nn_geo_features(bboxes_img, vertical_gap=0.3):
    """Edge geometry to the nearest neighbour in each direction, (N, 72)."""
    return fast_ops.margin_and_nn_geo(bboxes_img, 1, 1, vertical_gap)[1]


def _nms_boxes(boxes, scores, iou_thresh=0.5):
    """Greedy NMS. Returns kept (x1,y1,x2,y2) tuples."""
    if not boxes:
        return []
    order  = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    kept   = []
    while order:
        i = order.pop(0)
        kept.append(boxes[i])
        def iou(a, b):
            ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
            ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
            inter = max(0, ix2-ix1) * max(0, iy2-iy1)
            ua    = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
            return inter / ua if ua > 0 else 0.0
        order = [j for j in order if iou(boxes[i], boxes[j]) < iou_thresh]
    return kept


def decode_fcos(det_cls, det_reg, det_ctr, img_h, img_w,
                det_class_names, score_thresh=0.3, nms_iou=0.5):
    """Decode FCOS head outputs to detection boxes.

    Args:
        det_cls          : (num_det_classes, fH, fW) numpy float32
        det_reg          : (4, fH, fW) numpy float32, ltrb in [0,1]
        det_ctr          : (1, fH, fW) numpy float32, centerness logit
        img_h, img_w     : original image size
        det_class_names  : list of class name strings
        score_thresh     : minimum sigmoid(cls)*sigmoid(ctr) to keep
        nms_iou          : NMS IoU threshold

    Returns:
        list of dicts: {'bbox': [x1,y1,x2,y2], 'class_name': str, 'score': float}
    """
    fH, fW    = det_reg.shape[1], det_reg.shape[2]
    ctr_score = 1.0 / (1.0 + np.exp(-det_ctr[0]))    # (fH, fW)
    cls_probs = 1.0 / (1.0 + np.exp(-det_cls))        # (num_det_classes, fH, fW)

    results = []
    for ci, cls_name in enumerate(det_class_names):
        score_map = cls_probs[ci] * ctr_score          # (fH, fW)
        ys, xs    = np.where(score_map > score_thresh)
        raw_boxes, raw_scores = [], []
        for y, x in zip(ys, xs):
            left  = float(det_reg[0, y, x]) * img_w
            t  = float(det_reg[1, y, x]) * img_h
            r  = float(det_reg[2, y, x]) * img_w
            b  = float(det_reg[3, y, x]) * img_h
            cx = (x + 0.5) / fW * img_w
            cy = (y + 0.5) / fH * img_h
            x1, y1 = max(0, cx - left), max(0, cy - t)
            x2, y2 = min(img_w, cx + r), min(img_h, cy + b)
            if x2 > x1 and y2 > y1:
                raw_boxes.append((x1, y1, x2, y2))
                raw_scores.append(float(score_map[y, x]))
        for box in _nms_boxes(raw_boxes, raw_scores, nms_iou):
            results.append({
                'bbox'      : list(box),
                'class_name': cls_name,
                'score'     : raw_scores[raw_boxes.index(box)]
                              if box in raw_boxes else 0.0,
            })
    return results


# ---------------------------------------------------------------------------
# cv_pred features: stage1 FCOS detections as GNN input
#
# ONE implementation shared by save_stage1_lmdb (training lmdb) and the
# inference class, so both build exactly the same numbers.
# ---------------------------------------------------------------------------

_DEFAULT_DET_CLASSES = ['picture', 'table', 'formula']


def cv_pred_settings(model_section):
    """FCOS decoding settings used for the cv_pred features.

    model_section: the 'model' dict of the config (has 'stage1', 'stage2').
    Keys under model.stage2.cv_pred: score_thresh (default 0.3), nms_iou
    (default 0.5). The class list is model.stage1.det_classes (the order of
    the model's det_cls channels). These are independent of the inference
    class's det_score_thresh / det_nms_iou, which only affect the returned
    detections: the GNN input must not change with them.
    """
    s1 = model_section.get('stage1', {})
    cp = model_section.get('stage2', {}).get('cv_pred', {}) or {}
    return {
        'det_classes' : list(s1.get('det_classes', _DEFAULT_DET_CLASSES)),
        'score_thresh': float(cp.get('score_thresh', 0.3)),
        'nms_iou'     : float(cp.get('nms_iou', 0.5)),
    }


def compute_cv_pred_features(det_results, bboxes_img, edge_index,
                             det_class_names):
    """Node and edge features from the stage1 FCOS detections.

    Args:
        det_results     : decode_fcos() output, boxes in model-input pixels.
        bboxes_img      : (N, 4) node boxes in the same pixel coordinates.
        edge_index      : (2, E) int edge list.
        det_class_names : class names in det_cls channel order.

    Returns:
        node_feat (N, C) float32: per FCOS class, the highest score among
                  the detected boxes of that class that contain the node's
                  bbox center (0.0 when no such box).
        edge_feat (E, 1) float32: 1.0 when a single detected box (any class)
                  contains the centers of both bboxes of the edge, else 0.0.

    "Contains" is the bbox CENTER lying inside the detected box (borders
    included). The values are plain predictions of the frozen stage1, not
    trainable and never given a gradient.
    """
    bboxes_img = np.asarray(bboxes_img, dtype=np.float32).reshape(-1, 4)
    edge_index = np.asarray(edge_index).reshape(2, -1)
    N, E, C = bboxes_img.shape[0], edge_index.shape[1], len(det_class_names)
    node_feat = np.zeros((N, C), dtype=np.float32)
    edge_feat = np.zeros((E, 1), dtype=np.float32)
    if N == 0 or not det_results:
        return node_feat, edge_feat

    cls_idx = {n: i for i, n in enumerate(det_class_names)}
    unknown = sorted({d['class_name'] for d in det_results} - set(cls_idx))
    if unknown:
        raise ValueError(f'[cv_pred] detections of classes {unknown} are not '
                         f'in det_class_names {list(det_class_names)}')
    boxes  = np.array([d['bbox'] for d in det_results], dtype=np.float32)  # (K,4)
    scores = np.array([d['score'] for d in det_results], dtype=np.float32)  # (K,)
    kcls   = np.array([cls_idx[d['class_name']] for d in det_results])      # (K,)

    cx = (bboxes_img[:, 0] + bboxes_img[:, 2]) / 2.0                         # (N,)
    cy = (bboxes_img[:, 1] + bboxes_img[:, 3]) / 2.0
    inside = ((cx[None, :] >= boxes[:, 0:1]) & (cx[None, :] <= boxes[:, 2:3])
              & (cy[None, :] >= boxes[:, 1:2]) & (cy[None, :] <= boxes[:, 3:4]))  # (K,N)

    for c in range(C):
        m = inside & (kcls == c)[:, None]                                    # (K,N)
        if m.any():
            node_feat[:, c] = np.where(m, scores[:, None], 0.0).max(axis=0)
    if E > 0:
        both = inside[:, edge_index[0]] & inside[:, edge_index[1]]           # (K,E)
        edge_feat[:, 0] = both.any(axis=0).astype(np.float32)
    return node_feat, edge_feat


# ---------------------------------------------------------------------------
# Model input preparation
# ---------------------------------------------------------------------------

def build_node_neighbors(edge_index, num_nodes):
    """Neighbour table of the sparse SGC stage2 input 'node_nbr'.

    Row i lists, in ascending order, the distinct j with an edge i -> j in
    edge_index (2, E), padded with -1 to the largest row length K (at least
    1, so that a node without neighbour keeps one masked slot and gives the
    same NaN as the dense masked attention). Returns (num_nodes, K) int64.
    O(E log E).
    """
    ei = np.asarray(edge_index, dtype=np.int64).reshape(2, -1)
    n = int(num_nodes)
    key = np.unique(ei[0] * n + ei[1]) if ei.shape[1] else np.zeros(0, np.int64)
    src, dst = key // max(n, 1), key % max(n, 1)
    counts = np.bincount(src, minlength=n)
    k = max(1, int(counts.max()) if n else 1)
    table = np.full((n, k), -1, dtype=np.int64)
    start = np.concatenate([[0], np.cumsum(counts)[:-1]]) if n else counts
    table[src, np.arange(len(src)) - start[src]] = dst
    return table


def _check_half_edge_order(edge_index):
    """Raise ValueError unless edge_index follows the order a half_edges
    stage2 needs: E even, src < dst in the first half, and edge h + k equal
    to edge k reversed (h = E / 2). _build_edges always gives this order;
    the check guards edge lists changed by a pre_model hook or built by
    other callers of run_inference. O(E)."""
    ei = np.asarray(edge_index)
    E = ei.shape[1]
    h = E // 2
    if (E % 2 == 0
            and np.array_equal(ei[0, h:], ei[1, :h])
            and np.array_equal(ei[1, h:], ei[0, :h])
            and bool((ei[0, :h] < ei[1, :h]).all())):
        return
    raise ValueError(
        '[ViGraph] Stage 2 requires half_edges ordering. Supply forward '
        'pairs (src < dst) followed by the same pairs reversed, as in '
        'ViGraph._build_edges.')


def softmax(x):
    """Numerically stable softmax over the last axis."""
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class LayoutGraph:
    """Shared model operations. The host supplies sessions and model configuration."""

    def run_stage1(self, image_np):
        """Run stage 1 only.

        image_np (1,1,H,W) float32. Returns a dict output name -> array, as
        exported (batch dimension already removed), for example region_pred,
        text_pred, det_cls. Pass it to run_inference(stage1=...) to skip stage 1.
        """
        s1_out = self.session_s1.run(None, {'image': image_np})
        return dict(zip(self._s1_out_names, s1_out))

    def run_inference(self, image_np, bboxes_px, union_bboxes, edge_index,
                      text_patterns, margin_features=None, nn_geo_features=None,
                      return_features=False, stage1=None):
        """Run the selected model sessions on prepared arrays.

        image_np (1,1,H,W) float32; bboxes_px (N,4); union_bboxes (E,4);
        edge_index (2,E) int64; text_patterns (N,42); margin_features /
        nn_geo_features only when the model's feature_set needs them.
        Returns (node_logits, edge_logits, det_cls, det_reg, det_ctr).

        return_features=True appends a sixth element, a dict
        {'node_head_in': (N, D) or None, 'edge_head_in': (E, D) or None}:
        the inputs of the classification heads. They are None when the
        Stage 2 model does not expose these outputs.

        stage1: dict returned by run_stage1() for the same image. When
        given, stage 1 is not run again.
        """
        features = {'node_head_in': None, 'edge_head_in': None}
        # ---- Stage 1: backbone + decoders (skipped when given) ----
        s1 = stage1 if stage1 is not None else self.run_stage1(image_np)

        def _s1_get(*names):
            """First stage1 output present under any of `names`
            (later names are legacy aliases)."""
            for n in names:
                if n in s1:
                    return s1[n]
            raise KeyError(
                f'[ViGraph] Stage 1 has no output among {names}. '
                f'Available outputs are {self._s1_out_names}.')

        region_pred_np     = _s1_get('region_pred', 'mask_pred')  # (C, H, W)
        border_pred_np     = _s1_get('border_pred')               # (1, H, W)
        # 'dec-all' exports mask_dec_feat_0..n-1 instead of a single
        # mask_dec_feat; every such output is forwarded by name.
        mask_dec_feats_np  = {n: v for n, v in s1.items()
                              if n == 'mask_dec_feat'
                              or n.startswith('mask_dec_feat_')}
        border_dec_feat_np = _s1_get('border_dec_feat') # (F, H, W) or (0,)
        det_cls_np         = _s1_get('det_cls')
        det_reg_np         = _s1_get('det_reg')
        det_ctr_np         = _s1_get('det_ctr')

        # ---- Stage 2: GNN heads (no backbone re-execution) ----
        # Feed exactly the inputs this stage2 graph declares. The same
        # tensor is offered under its legacy name too (mask_pred), so
        # Older models use the mask_pred output name.
        s2_candidates = {
            'region_pred'    : region_pred_np,
            'mask_pred'      : region_pred_np,
            'border_pred'    : border_pred_np,
            'border_dec_feat': border_dec_feat_np,
            'bboxes'         : bboxes_px,
            'union_bboxes'   : union_bboxes,
            'edge_index'     : edge_index,
            'text_patterns'  : text_patterns,
        }
        s2_candidates.update(mask_dec_feats_np)
        # 'image-line-edge': page profiles are stage1 outputs.
        for _ln in ('line_row', 'line_col'):
            if _ln in s1:
                s2_candidates[_ln] = s1[_ln]
        if margin_features is not None:
            s2_candidates['margin_features'] = margin_features
        if nn_geo_features is not None:
            s2_candidates['nn_geo_features'] = nn_geo_features
        if self.cv_node or self.cv_edge:
            cv_n, cv_e = self._cv_pred_features(
                det_cls_np, det_reg_np, det_ctr_np, bboxes_px, edge_index)
            s2_candidates['cv_node_features'] = cv_n
            s2_candidates['cv_edge_features'] = cv_e

        if self.stage2_half_edges:
            _check_half_edge_order(edge_index)
        if 'node_nbr' in self._s2_in_names:
            neighbors = getattr(self, '_build_node_neighbors', build_node_neighbors)
            s2_candidates['node_nbr'] = neighbors(edge_index, len(bboxes_px))

        missing = [n for n in self._s2_in_names if n not in s2_candidates]
        if missing:
            raise RuntimeError(
                f'[ViGraph] Missing Stage 2 inputs {missing}. '
                f'The model expects {self._s2_in_names}. '
                f'Available inputs are {sorted(s2_candidates)}. '
                'For margin_features or nn_geo_features, check that '
                'model.stage2.feature_set matches the model.')
        s2_inputs = {n: s2_candidates[n] for n in self._s2_in_names}

        s2_out = self.session_s2.run(None, s2_inputs)
        node_logits, edge_logits = s2_out[0], s2_out[1]
        _s2o = dict(zip(self._s2_out_names, s2_out))
        for _k in features:
            features[_k] = _s2o.get(_k)
        if return_features:
            return (node_logits, edge_logits,
                    det_cls_np, det_reg_np, det_ctr_np, features)
        return node_logits, edge_logits, det_cls_np, det_reg_np, det_ctr_np

    def _cv_pred_features(self, det_cls_np, det_reg_np, det_ctr_np,
                          bboxes_px, edge_index):
        """cv_node_features (N, C) and cv_edge_features (E, 1) from the
        stage1 FCOS outputs, in model-input pixel coordinates."""
        names = self.cv_pred['det_classes']
        if det_cls_np.shape[0] != len(names):
            raise ValueError(
                f'[ViGraph] stage1 det_cls has {det_cls_np.shape[0]} classes '
                f'but model.stage1.det_classes lists {len(names)}: {names}')
        dets = decode_fcos(det_cls_np, det_reg_np, det_ctr_np,
                           self.img_h, self.img_w, names,
                           score_thresh=self.cv_pred['score_thresh'],
                           nms_iou=self.cv_pred['nms_iou'])
        return compute_cv_pred_features(dets, bboxes_px, edge_index, names)

    def _build_stage2_inputs(self, bboxes_px, texts, bboxes_src=None):
        """Everything stage2 needs besides the stage1 outputs and the boxes.

        Returns (edge_index (2,E) int64, union_bboxes (E,4) float32,
        text_patterns (N,42) float32, margin_features (N,4) or None,
        nn_geo_features (N,72) or None). bboxes_src: boxes in source image
        pixels for the edge search (see _build_edges). Used by predict() and by the
        pipeline-gap diagnosis so both build these inputs by the same code.
        """
        # ------------------------------------------------------------------
        # Edges
        # ------------------------------------------------------------------
        edge_index, union_bboxes = self._build_edges(bboxes_px, bboxes_src)

        # ------------------------------------------------------------------
        # Text pattern features (N, 42)
        # ------------------------------------------------------------------
        def _content_features(text):
            n = len(text)
            if n == 0:
                return [0.0, 0.0]
            num_ratio = sum(c.isdigit() for c in text) / n
            sym_ratio = sum(
                not c.isalnum() and not c.isspace() for c in text) / n
            return [float(num_ratio), float(sym_ratio)]

        pattern_vecs  = [get_text_pattern(t, return_vector=True) for t in texts]
        content_vecs  = [_content_features(t) for t in texts]
        text_patterns = np.array(
            [p + c for p, c in zip(pattern_vecs, content_vecs)],
            dtype=np.float32)  # (N, 42)

        # ------------------------------------------------------------------
        # Optional extra node features (margin, nn_geo)
        # ------------------------------------------------------------------
        margin_features = None
        nn_geo_features = None

        want_margin = 'margin' in self.feature_set
        want_geo = 'nn_geo' in self.feature_set
        if want_margin or want_geo:      # both use the same distance matrices
            margin_features, nn_geo_features = self.graph_ops.margin_and_nn_geo(
                bboxes_px, self.img_w, self.img_h, self.vertical_gap)
            if not want_margin:
                margin_features = None
            if not want_geo:
                nn_geo_features = None
        return (edge_index, union_bboxes, text_patterns,
                margin_features, nn_geo_features)

    def _build_edges(self, bboxes_px, bboxes_edge=None):
        """Build directed edges using get_edge_by_directional_nn.

        bboxes_edge: boxes the nearest-neighbour search runs on. The training
        dataset searches in SOURCE image coordinates (bboxes_src), which is
        not the same graph as in resized image coordinates when the source
        is not square. None -> bboxes_px. The union boxes always come from
        bboxes_px (image coordinates), as in the dataset.

        Returns
        -------
        edge_index   : np.ndarray (2, E) int64
        union_bboxes : np.ndarray (E, 4) float32
        """
        N = len(bboxes_px)
        if N == 0:
            return (np.zeros((2, 0), dtype=np.int64),
                    np.zeros((0, 4),  dtype=np.float32))

        edge_list = self.graph_ops.directional_nn_edges(
            bboxes_px if bboxes_edge is None else bboxes_edge,
            dist_threshold=self.max_nodes,
            vertical_gap=self.vertical_gap,
        )
        if not edge_list:
            return (np.zeros((2, 0), dtype=np.int64),
                    np.zeros((0, 4),  dtype=np.float32))

        edges_fwd = np.asarray(edge_list, dtype=np.int64)
        edge_index = np.concatenate([edges_fwd, edges_fwd[:, [1, 0]]], axis=0).T  # (2, E)

        src, dst = edge_index[0], edge_index[1]
        union_bboxes = np.empty((len(src), 4), dtype=np.float32)
        np.minimum(bboxes_px[src, :2], bboxes_px[dst, :2], out=union_bboxes[:, :2])
        np.maximum(bboxes_px[src, 2:], bboxes_px[dst, 2:], out=union_bboxes[:, 2:])

        return edge_index, union_bboxes

    def _postprocess_full(self, node_logits, edge_logits, edge_index,
                          bboxes_pt, edge_threshold=None):
        """postprocess() plus the intermediate predictions.

        Returns (groups, node_labels (N,), node_scores (N,),
        edge_labels (E,)).
        """
        if edge_threshold is None:
            edge_threshold = self.edge_threshold
        N = node_logits.shape[0]
        if N == 0:
            return ([], np.zeros(0, dtype=np.int64),
                    np.zeros(0, dtype=np.float32),
                    np.zeros(0, dtype=np.int64))

        node_cls, node_score, edge_labels = self._decode_labels(
            node_logits, edge_logits, edge_index, edge_threshold)
        groups = self._group_nodes(node_cls, node_score, edge_index,
                                   edge_labels, bboxes_pt)
        return groups, node_cls, node_score, edge_labels

    def _decode_labels(self, node_logits, edge_logits, edge_index,
                       edge_threshold=None):
        """Logits -> (node_labels (N,), node_scores (N,), edge_labels (E,))."""
        if edge_threshold is None:
            edge_threshold = self.edge_threshold
        N = node_logits.shape[0]
        # Node classification
        node_probs           = softmax(node_logits)
        predicted_node_cls   = node_probs.argmax(axis=1)
        predicted_node_score = node_probs[np.arange(N), predicted_node_cls]

        # Edge classification
        E = edge_index.shape[1] if edge_index.ndim == 2 else 0
        if E > 0 and edge_logits.size > 0 and getattr(self, 'stage2_half_edges', False):
            if edge_threshold <= 0.0:
                predicted_edge_labels = np.ones(E, dtype=np.int64)
            elif edge_threshold >= 1.0:
                predicted_edge_labels = np.zeros(E, dtype=np.int64)
            else:
                thr = float(np.log(edge_threshold / (1.0 - edge_threshold)))
                predicted_edge_labels = ((edge_logits[:, 1] - edge_logits[:, 0]) > thr).astype(np.int64)
        elif E > 0 and edge_logits.size > 0:
            edge_probs            = softmax(edge_logits)
            predicted_edge_labels = (edge_probs[:, 1] > edge_threshold
                                     ).astype(np.int64)
        else:
            predicted_edge_labels = np.zeros(E, dtype=np.int64)
        return predicted_node_cls, predicted_node_score, predicted_edge_labels

    def _group_nodes(self, node_labels, node_scores, edge_index, edge_labels,
                     bboxes_pt):
        """Labels -> groups (each with class_name). Pure function of its
        arguments, so a hook can change labels and call it again."""
        groups = group_node_by_edge(
            node_labels, node_scores, edge_index, edge_labels,
            bboxes_pt, self.class_priority_list,
        )
        for g in groups:
            cls_idx = int(g['group_class'])
            g['class_name'] = (self.class_names[cls_idx]
                               if 0 <= cls_idx < len(self.class_names)
                               else str(cls_idx))
        return groups
