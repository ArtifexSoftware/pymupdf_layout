"""ViGraph layout inference for the PyMuPDF adapter.

MuRuntime supplies the stage and table sessions. The .onnx suffix on a
session identifier is part of the model contract recorded in the MuPack.
Only the inference configuration is read from the resources/onnx directory.
"""

import os
import functools
from pathlib import Path

import yaml
from ..common_util import resize_image, to_gray
import numpy as np
import pymupdf

from .hooks import HookRegistry, HookContext, EVENTS as HOOK_EVENTS  # noqa: F401
from .styles import style_hook
from .outputs import html_handler, xml_handler, DEFAULT_PRIORITY
from .DefaultSorter import DefaultSorter
from .CNN4GNNTable import CNN4GNNTable
from .. import fast_ops, table_util
from .HTMLRenderer import HTMLRenderer as HTMLRenderer
from .._layout_graph import (
    LayoutGraph, cv_pred_settings, decode_fcos,
    build_node_neighbors as build_node_neighbors,
    compute_cv_pred_features as compute_cv_pred_features,
    _check_half_edge_order as _check_half_edge_order,
    _get_directional_margin_features as _get_directional_margin_features,
    _get_nn_geo_features as _get_nn_geo_features,
    _nms_boxes as _nms_boxes,
    softmax as softmax,
)

# ---------------------------------------------------------------------------
# The runtime passes the layout model identifiers and its YAML together.
# Both supported layout versions use the same table model.
# ---------------------------------------------------------------------------
CONFIG_DIR = Path(__file__).resolve().parent.parent / 'resources' / 'onnx'
TABLE_MODEL_TYPES = ('ViGraphTable',)
DEFAULT_TABLE_ONNX_PATH = str(CONFIG_DIR / 'cnn4gnn_table_150-64f_multi.onnx')
DEFAULT_TABLE_YAML_PATH = str(CONFIG_DIR / 'cnn4gnn_table_150-64f_multi.yaml')


def normalize_ocr_result(result, img_hw):
    """Validate and clean the return value of an ocr_func.

    Applied to every ocr_func, so a custom function gets the same cleaning as
    the built-in one: boxes are clipped to the image, and entries with a
    blank text, a non-finite value or an empty box are dropped.

    Args:
        result : the value returned by ocr_func, (bboxes, texts).
        img_hw : (height, width) of the image given to ocr_func.

    Returns:
        (boxes, texts): np.ndarray (N, 4) float32 and list of N str.

    Raises:
        ValueError when the result does not follow the ocr_func contract.
    """
    try:
        bboxes, texts = result
    except (TypeError, ValueError):
        raise ValueError(
            '[CNN4GNN] ocr_func must return a pair (bboxes, texts)') from None
    texts = [str(t) for t in texts]
    boxes = np.asarray(bboxes, dtype=np.float32)
    if boxes.size == 0:
        if texts:
            raise ValueError(
                f'[CNN4GNN] ocr_func returned no bboxes but {len(texts)} texts')
        return np.zeros((0, 4), dtype=np.float32), []
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(
            f'[CNN4GNN] ocr_func bboxes must have shape (N, 4), '
            f'got {boxes.shape}')
    if len(texts) != len(boxes):
        raise ValueError(
            f'[CNN4GNN] ocr_func returned {len(boxes)} bboxes but '
            f'{len(texts)} texts')

    h, w = img_hw
    finite = np.isfinite(boxes).all(axis=1)
    boxes = np.nan_to_num(boxes)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
    keep = (finite
            & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            & np.array([bool(t.strip()) for t in texts]))
    return (np.ascontiguousarray(boxes[keep]),
            [t for t, k in zip(texts, keep) if k])


# ---------------------------------------------------------------------------
# Main inference class
# ---------------------------------------------------------------------------

USE_OCR_MODES = ('auto', 'always')


def normalize_use_ocr(value):
    """use_ocr option -> None, 'auto' or 'always'.

    None  : the text layer of a PDF page is used, no OCR.
    'auto': OCR only when is_ocr_needed() says so.
    'always': OCR for every PDF page, the text layer is ignored.
    For older callers False means None and True means 'auto'.
    """
    if value is None or value is False:
        return None
    if value is True:
        return 'auto'
    if value in USE_OCR_MODES:
        return value
    raise ValueError(f'[CNN4GNN] use_ocr must be None, "auto" or "always", '
                     f'got {value!r}')


class CNN4GNN(LayoutGraph):
    """ViGraph CNN4GNN layout analysis model.

    The network is deployed as two stages. Stage 1 (backbone +
    decoders) runs once per page.  Stage 2 (GNN heads) receives the
    intermediate tensors from Stage 1 directly, so the backbone is never
    re-executed (see create_data / is_ocr_needed / predict).

    Parameters
    ----------
    model_cfg_path    : path to the inference YAML.
    stage1_onnx_path, stage2_onnx_path : session identifiers for the selected pack.
    session_factory   : resolve each identifier to a MuRuntime session.
    edge_threshold    : float -- minimum edge probability to classify as connected.
    det_score_thresh  : float -- minimum FCOS detection score.
    det_nms_iou       : float -- NMS IoU threshold for FCOS detections.
    verbose           : bool  -- False (default) = the constructor and the
                        built-in OCR print no messages.
    table_model_type  : 'ViGraphTable' (default) or None.
                        None = no table recognition (table groups get no
                        table_cells). ViGraphTable uses CNN4GNNTable and
                        fills table_cells only (table_grid is always None).
                        Its model is loaded on the first table, or
                        explicitly by load_table_model(), which also accepts
                        a session identifier and configuration. A PDF page with a text layer
                        gives it the nodes of that layer; OCR and image
                        pages give it the OCR boxes and the page image.
                        The model runs on CPU. The legacy 'TableGridModelV5'
                        has been removed and raises ValueError.
    use_sort          : bool -- True (default) = predict() puts the groups in
                        reading order with DefaultSorter (page-header first,
                        page-footer last, body by column and position). The
                        per call keyword do_sort=False turns it off. False =
                        groups stay in the order of their first text node.
    ocr_func          : callable or None -- OCR used for image inputs and for
                        PDF pages without a text layer:
                        ocr_func(bgr_img) -> (bboxes, texts), with bgr_img a
                        BGR uint8 (H, W, 3) array, bboxes N line level boxes
                        [x1, y1, x2, y2] in pixels of bgr_img and texts N
                        str. None uses the bundled ViGraph OCR models. Exceptions raised by ocr_func are
                        not caught. Can be replaced later through the
                        attribute self.ocr_func.
    """

    _table_class = CNN4GNNTable

    def __init__(self,
                 model_cfg_path,
                 stage1_onnx_path,
                 stage2_onnx_path,
                 edge_threshold    = 0.55,
                 det_score_thresh  = 0.3,
                 det_nms_iou       = 0.5,
                 table_model_type     = 'ViGraphTable',
                 ocr_func             = None,
                 use_sort             = True,
                 verbose              = False, *, session_factory):

        self.verbose = verbose

        # Optional hook that can replace the stage2 logits before decoding
        # (see _apply_logits_hook). None = the model output is used as is.
        self.logits_hook      = None

        self.edge_threshold   = edge_threshold
        self.det_score_thresh = det_score_thresh
        self.det_nms_iou      = det_nms_iou
        self.use_sort         = use_sort
        self.sorter           = DefaultSorter()

        # ------------------------------------------------------------------
        # Load model config
        # ------------------------------------------------------------------
        with open(model_cfg_path, 'rb') as f:
            self.model_cfg = yaml.safe_load(f)

        data_cfg = self.model_cfg.get('data', {})
        self.class_names = data_cfg.get('class_list', [])
        self.class_map   = {n: i for i, n in enumerate(self.class_names)}
        # Alias kept so that code written against BoxRFDGNN keeps working.
        self.data_class_names = self.class_names
        self.data_class_map   = self.class_map

        self.class_priority_list = data_cfg.get('class_priority', [])
        self.det_classes = data_cfg.get('det_classes', ['picture', 'table', 'formula'])

        ds_cfg = self.model_cfg.get('dataset', {})
        self.vertical_gap = float(ds_cfg.get('vertical_gap',
                                   data_cfg.get('vertical_gap', 0.3)))
        self.max_nodes    = int(ds_cfg.get('max_nodes', 5000))
        # A scale of 1 renders one pixel per PDF point before resizing.
        self.render_scale = float(ds_cfg.get('render_scale', 1.0))

        # stage1_feat_type and feature_set determine which tensors stage2 needs
        model_s2 = self.model_cfg.get('model', {}).get('stage2', {})
        self.stage1_feat_type = model_s2.get('stage1_feat_type', 'result')
        self.feature_set      = set(model_s2.get('feature_set', []) or [])
        # cv_pred_*: GNN inputs built from the stage1 FCOS output (see
        # compute_cv_pred_features); needs the split stage1 / stage2 models.
        self.cv_node = 'cv_pred_node' in self.feature_set
        self.cv_edge = 'cv_pred_edge' in self.feature_set
        self.cv_pred = cv_pred_settings(self.model_cfg.get('model', {}))

        # ------------------------------------------------------------------
        # Runtime sessions
        # ------------------------------------------------------------------
        self._session_factory = session_factory
        self.session_s1 = session_factory(stage1_onnx_path)
        self.session_s2 = session_factory(stage2_onnx_path)
        # Stage1 outputs / stage2 inputs are addressed BY NAME, never by
        # position or hard-coded key: the exported tensor set changes
        # whenever the model's export signature does (e.g. the 9-output
        # layout with mask_pred became the 11-output layout with
        # region_pred/text_pred), and positional indices silently break.
        self._s1_out_names = [o.name for o in self.session_s1.get_outputs()]
        self._s2_in_names  = [i.name for i in self.session_s2.get_inputs()]
        self._s2_out_names = [o.name for o in self.session_s2.get_outputs()]
        meta = (self.session_s2.get_modelmeta().custom_metadata_map
                if hasattr(self.session_s2, 'get_modelmeta') else {})
        self.stage2_half_edges = meta.get('cnn4gnn.half_edges') == '1'
        # Version-specific table behavior is selected by the deployment.
        self.style_tables = True
        self.graph_ops = fast_ops
        self.table_ops = table_util
        self._log(f'[CNN4GNN] Stage 1: {stage1_onnx_path}')
        self._log(f'[CNN4GNN] Stage 2: {stage2_onnx_path}')

        # ------------------------------------------------------------------
        # Image size: inferred from session input shape (most reliable).
        # stage1 input: (1, 1, H, W). If exported with dynamic H/W axes the
        # shape values are strings -- fall back to config or safe default.
        # ------------------------------------------------------------------
        def _infer_img_size(session):
            shape = session.get_inputs()[0].shape
            if len(shape) >= 4:
                h, w = shape[2], shape[3]
                if isinstance(h, int) and isinstance(w, int) and h > 0 and w > 0:
                    return w, h
            return None

        inferred = _infer_img_size(self.session_s1)
        if inferred is not None:
            self.img_w, self.img_h = inferred
        else:
            ds_sz = ds_cfg.get('image_size', None)
            if ds_sz is None:
                raise KeyError(
                    "[CNN4GNN] 'data.image_size' is required in the model config "
                    "but was not found. Please set it explicitly "
                    "(e.g. data.image_size: [300, 300]).")
            self.img_w, self.img_h = int(ds_sz[0]), int(ds_sz[1])

        if ocr_func is None:
            from .ocr import BuiltinOCR
            from .._native.models import ort_factory
            ocr_func = BuiltinOCR(ort_factory())
        self.ocr_func = ocr_func

        # ------------------------------------------------------------------
        # Table model
        #   None             : no table recognition.
        #   ViGraphTable     : CNN4GNNTable (default), loaded on first use or
        #                      by load_table_model(). Runs on CPU.
        # ------------------------------------------------------------------
        if table_model_type == 'TableGridModelV5':
            raise ValueError(
                "[CNN4GNN] table_model_type 'TableGridModelV5' has been "
                "removed; use 'ViGraphTable' or None")
        if (table_model_type is not None
                and table_model_type not in TABLE_MODEL_TYPES):
            raise ValueError(
                f'[CNN4GNN] table_model_type must be None or one of '
                f'{TABLE_MODEL_TYPES}, got {table_model_type!r}')
        self.table_model_type     = table_model_type
        self.table_model          = None    # CNN4GNNTable

        if table_model_type is not None and 'table' not in self.class_names:
            self._log('[CNN4GNN] Warning: "table" is not in class_list, '
                      'table extraction is disabled.')
            self.table_model_type = None

        self._log(f'[CNN4GNN] Classes   : {self.class_names}')
        self._log(f'[CNN4GNN] Image size: {self.img_w}x{self.img_h}')
        self._log(f'[CNN4GNN] Source render scale: {self.render_scale} '
                  f'(page image resized to the model input size, as in the '
                  f'training dataset)')

    # ------------------------------------------------------------------
    # Event hooks (see hooks.py)
    # ------------------------------------------------------------------

    @property
    def hooks(self):
        reg = self.__dict__.get('_hooks')
        if reg is None:
            reg = HookRegistry()
            self.__dict__['_hooks'] = reg
        return reg

    def hook(self, event, fn=None, priority=0, on_error='raise', name=None):
        """Register fn(ctx) for an event. Usable as a decorator when fn is None.

        Events: pre_create_data, post_create_data, pre_model, post_model,
        pre_postprocess, post_postprocess, post_table, finalize.
        Hooks run by ascending priority, then by registration order.
        on_error: 'raise' (default) or 'skip' (ignore an exception of the hook).
        """
        if fn is None:
            def deco(f):
                self.hooks.add(event, f, priority, on_error, name)
                return f
            return deco
        self.hooks.add(event, fn, priority, on_error, name)
        return fn

    def enable_styles(self):
        """Fill data['spans'] (bold, italic, underline, strike, mono, sup,
        highlight) of PDF text layer pages, so that HTML carries inline
        styles. Same as hook('post_create_data', styles.style_hook)."""
        if style_hook.__name__ not in self.hooks.names('post_create_data'):
            self.hook('post_create_data', style_hook, priority=100)

    def disable_styles(self):
        return self.unhook('post_create_data', style_hook)

    def unhook(self, event, fn):
        """Remove fn from an event. Returns the number of removed entries."""
        return self.hooks.remove(event, fn)

    def _emit_finalize(self, page, data, groups, extra=(), **fields):
        """Emit finalize and return ctx.outputs (also kept as last_outputs).

        extra: (fn, priority, name) handlers for this call only, used by
        to_html / to_xml for their default handler.
        """
        hooks = self.hooks
        if not hooks.has('finalize') and not extra:
            self.last_outputs = {}
            return {}
        ctx = HookContext(model=self, page=page, data=data, groups=groups,
                          texts=data['text'], bboxes_pt=data['bboxes'],
                          **fields)
        hooks.emit('finalize', ctx, extra=extra)
        self.last_outputs = ctx.outputs
        return ctx.outputs

    def _log(self, msg):
        """print(msg) only when verbose is True."""
        if getattr(self, 'verbose', False):
            print(msg)

    # ------------------------------------------------------------------
    # Internal: page -> image array
    # ------------------------------------------------------------------

    def _render_source(self, page, scale=None):
        """Render the page like the training data: COLOR, page size
        (render_scale), no resizing yet. Returns a BGR uint8 array
        (src_h, src_w, 3). scale overrides render_scale (used for the
        scale 1 table crops).

        The PKL image is this color render stored as JPEG; the training
        dataset decodes it with IMREAD_COLOR (BGR), resizes it with
        resize_image and only then applies to_gray (see
        CNN4GNNDataset._process_raw). _source_to_image does the same here.
        """
        s   = self.render_scale if scale is None else float(scale)
        mat = pymupdf.Matrix(s, s)
        pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csRGB)
        rgb = np.frombuffer(pix.samples_mv, dtype=np.uint8).reshape(
            pix.height, pix.width, 3)
        return rgb[:, :, ::-1].copy(order="C")      # RGB -> BGR

    def _source_to_image(self, src):
        """BGR uint8 source image -> model input (H, W) float32 in [0, 1]:
        resize_image to (img_w, img_h), to_gray, min-max, as the dataset."""
        arr = resize_image(src, (self.img_w, self.img_h))
        arr = to_gray(arr).astype(np.float32) / 255.0
        mn, mx = arr.min(), arr.max()
        if mx > mn:
            arr = (arr - mn) / (mx - mn)
        return arr  # (H, W) float32

    def _page_to_image(self, page):
        """Render a pymupdf.Page to the model input (H, W) float32."""
        return self._source_to_image(self._render_source(page))

    def _prepare_page(self, page):
        """Everything predict() derives from a PDF page before the model.

        Returns a dict: image (H, W) float32, bboxes_px (N,4) image-pixel
        coords, bboxes_pt (N,4) PDF points, bboxes_src (N,4) coordinates of
        the SOURCE image (the coordinate system the training dataset builds
        its edges in), texts.
        """
        src = self._render_source(page)
        sh, sw = src.shape[:2]
        bboxes_px, bboxes_pt, texts, bboxes_src = self._extract_bboxes_full(
            page, src_wh=(sw, sh))
        return {'image': self._source_to_image(src), 'src': src,
                'bboxes_px': bboxes_px,
                'bboxes_pt': bboxes_pt, 'bboxes_src': bboxes_src,
                'texts': texts}

    # ------------------------------------------------------------------
    # Internal: extract PDF text bboxes and texts
    # ------------------------------------------------------------------

    def _extract_bboxes(self, page):
        """Extract line-level bboxes and text from PDF text layer.

        Returns
        -------
        bboxes_px : np.ndarray (N, 4) float32 -- image-pixel coords (CNN input scale)
        bboxes_pt : np.ndarray (N, 4) float32 -- PDF point coords (original page scale)
        texts     : list[str] of length N
        """
        bboxes_px, bboxes_pt, texts, _ = self._extract_bboxes_full(page)
        return bboxes_px, bboxes_pt, texts

    def _extract_bboxes_full(self, page, src_wh=None):
        """_extract_bboxes plus bboxes_src: the boxes in pixels of the
        source image of size src_wh = (src_w, src_h) (None -> zeros (0,4)
        placeholder equal to bboxes_px). Same scaling the dataset uses:
        pt * (src_size / page_size)."""
        pw, ph = page.rect.width, page.rect.height
        sx = self.img_w / pw
        sy = self.img_h / ph
        if src_wh is not None:
            ux, uy = src_wh[0] / pw, src_wh[1] / ph

        page_dict = page.get_text('dict',
                                  flags=pymupdf.TEXT_PRESERVE_WHITESPACE)
        bboxes_px, bboxes_pt, texts, bboxes_src = [], [], [], []
        for block in page_dict.get('blocks', []):
            if block.get('type') != 0:
                continue
            for line in block.get('lines', []):
                bbox = line.get('bbox')
                if not bbox or len(bbox) != 4:
                    continue
                x1, y1, x2, y2 = bbox
                if x2 <= x1 or y2 <= y1:
                    continue
                text = ''.join(s.get('text', '') for s in line.get('spans', []))
                # Skip lines that are empty or whitespace-only (matches
                # CNN4GNNDataset filtering so train/inference inputs are consistent)
                if not text.strip():
                    continue
                bboxes_pt.append([x1,    y1,    x2,    y2   ])  # PDF point coords
                bboxes_px.append([x1*sx, y1*sy, x2*sx, y2*sy])  # CNN input coords
                if src_wh is not None:
                    bboxes_src.append([x1*ux, y1*uy, x2*ux, y2*uy])
                texts.append(text)

        if not bboxes_px:
            z = np.zeros((0, 4), dtype=np.float32)
            return z, z.copy(), [], z.copy()
        px = np.array(bboxes_px, dtype=np.float32)
        src = (np.array(bboxes_src, dtype=np.float32)
               if src_wh is not None else px)
        return px, np.array(bboxes_pt, dtype=np.float32), texts, src

    def _logits_hook_adapter(self, hook):
        """post_model handler that calls the old style logits hook(dict)."""
        def adapter(ctx):
            ctx.node_logits, ctx.edge_logits = self._apply_logits_hook(hook, {
                'node_logits'     : ctx.node_logits,
                'edge_logits'     : ctx.edge_logits,
                'node_head_in'    : ctx.node_head_in,
                'edge_head_in'    : ctx.edge_head_in,
                'edge_index'      : ctx.edge_index,
                'bboxes_px'       : ctx.bboxes_px,
                'bboxes_pt'       : ctx.bboxes_pt,
                'union_bboxes'    : ctx.union_bboxes,
                'texts'           : ctx.texts,
                'text_patterns'   : ctx.text_patterns,
                'margin_features' : ctx.margin_features,
                'nn_geo_features' : ctx.nn_geo_features,
                'det_cls'         : ctx.det_cls,
                'det_reg'         : ctx.det_reg,
                'det_ctr'         : ctx.det_ctr,
                'page'            : ctx.page,
                'img_size'        : (self.img_w, self.img_h),
            })
        return adapter

    def _apply_logits_hook(self, hook, ctx):
        """Let `hook` replace the stage2 logits; return (node, edge).

        hook(ctx) is called with a dict (see predict) and returns None (keep
        the model output) or a dict with optional 'node_logits' /
        'edge_logits' arrays replacing the respective output. A replacement
        must have the shape of the original and be finite; anything else is
        an error, never silently ignored.
        """
        node_logits, edge_logits = ctx['node_logits'], ctx['edge_logits']
        res = hook(ctx)
        if res is None:
            return node_logits, edge_logits
        if not isinstance(res, dict):
            raise TypeError(
                f'[CNN4GNN] logits hook must return None or a dict with '
                f"'node_logits' / 'edge_logits', got {type(res).__name__}")
        unknown = set(res) - {'node_logits', 'edge_logits'}
        if unknown:
            raise KeyError(
                f'[CNN4GNN] logits hook returned unknown keys {sorted(unknown)}')
        out = {'node_logits': node_logits, 'edge_logits': edge_logits}
        for k in ('node_logits', 'edge_logits'):
            v = res.get(k)
            if v is None:
                continue
            v = np.asarray(v, dtype=np.float32)
            if v.shape != out[k].shape:
                raise ValueError(
                    f'[CNN4GNN] logits hook returned {k} of shape {v.shape}, '
                    f'expected {out[k].shape}')
            if not np.isfinite(v).all():
                raise ValueError(
                    f'[CNN4GNN] logits hook returned non-finite {k}')
            out[k] = v
        return out['node_logits'], out['edge_logits']

    # ------------------------------------------------------------------
    # Internal: OCR-based bbox extraction (delegated to self.ocr_func)
    # ------------------------------------------------------------------

    def _run_ocr(self, bgr_img, ocr_func=None):
        """Call ocr_func (default self.ocr_func) on a BGR image and clean the
        result.

        Returns (boxes, texts): boxes (N, 4) float32 in pixels of bgr_img.
        Exceptions of ocr_func are not caught.
        """
        fn = ocr_func if ocr_func is not None else self.ocr_func
        return normalize_ocr_result(fn(bgr_img), bgr_img.shape[:2])

    def _extract_bboxes_ocr(self, bgr_img, ocr_func=None):
        """Line level bboxes and texts of an image input, via ocr_func.

        The image itself is the page, so the page units are image pixels.

        Returns
        -------
        bboxes_px : np.ndarray (N, 4) float32 -- CNN input scale coords
        bboxes_pt : np.ndarray (N, 4) float32 -- original image pixel coords
        texts     : list[str] of length N
        """
        H_orig, W_orig = bgr_img.shape[:2]
        sx = self.img_w / W_orig
        sy = self.img_h / H_orig

        bboxes_pt, texts = self._run_ocr(bgr_img, ocr_func)
        if not texts:
            return (np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0, 4), dtype=np.float32),
                    [])
        bboxes_px = bboxes_pt * np.array([sx, sy, sx, sy],  # CNN input scale
                                         dtype=np.float32)
        return bboxes_px, bboxes_pt, texts

    def _extract_bboxes_ocr_page(self, src, page_size, ocr_func=None):
        """Same as _extract_bboxes_ocr for a PDF page without a text layer.

        OCR runs on the full resolution source render (src, render_scale), not
        on the downscaled model input. The boxes are converted back to the
        coordinate systems of a normal PDF page: PDF points, model input
        pixels and source pixels.

        Returns
        -------
        bboxes_px, bboxes_pt, texts, bboxes_src  (same order as
        _extract_bboxes_full)
        """
        sh, sw = src.shape[:2]
        pw, ph = page_size
        boxes_src, texts = self._run_ocr(src, ocr_func)
        if not texts:
            z = np.zeros((0, 4), dtype=np.float32)
            return z, z.copy(), [], z.copy()
        to_pt = np.array([pw / sw, ph / sh, pw / sw, ph / sh],
                         dtype=np.float32)
        to_px = np.array([self.img_w / sw, self.img_h / sh,
                          self.img_w / sw, self.img_h / sh], dtype=np.float32)
        return boxes_src * to_px, boxes_src * to_pt, texts, boxes_src

    # ------------------------------------------------------------------
    # Internal: image array preparation (image path)
    # ------------------------------------------------------------------

    def _image_to_array(self, bgr_img):
        """Convert a BGR uint8 ndarray to the normalised float32 input
        expected by the model: (H, W) float32 in [0, 1], resized to
        (self.img_h, self.img_w).
        """
        gray = to_gray(bgr_img)
        gray = resize_image(gray, (self.img_w, self.img_h))
        arr  = gray.astype(np.float32) / 255.0
        mn, mx = arr.min(), arr.max()
        if mx > mn:
            arr = (arr - mn) / (mx - mn)
        return arr  # (H, W) float32

    # ------------------------------------------------------------------
    # Public: postprocess (logits -> groups), usable without model sessions
    # ------------------------------------------------------------------

    @classmethod
    def for_postprocess(cls, model_cfg_path, edge_threshold=0.55):
        """Instance that can only run postprocess() (no model sessions).

        Used to turn cached stage2 logits into detections without exporting
        or running any model.
        """
        self = object.__new__(cls)
        self.verbose = False
        self.edge_threshold = edge_threshold
        with open(model_cfg_path, 'rb') as f:
            self.model_cfg = yaml.safe_load(f)
        data_cfg = self.model_cfg.get('data', {})
        self.class_names         = data_cfg.get('class_list', [])
        self.class_map           = {n: i for i, n in enumerate(self.class_names)}
        self.data_class_names    = self.class_names
        self.data_class_map      = self.class_map
        self.class_priority_list = data_cfg.get('class_priority', [])
        self.table_model_type     = None
        self.table_model          = None
        return self

    def postprocess(self, node_logits, edge_logits, edge_index, bboxes_pt,
                    edge_threshold=None):
        """Stage2 logits -> groups (each with 'class_name').

        node_logits : (N, num_node_classes) float
        edge_logits : (E, num_edge_classes) float
        edge_index  : (2, E) int64
        bboxes_pt   : (N, 4) node bboxes in PDF point coordinates
        """
        return self._postprocess_full(node_logits, edge_logits, edge_index,
                                      bboxes_pt, edge_threshold)[0]


    # ------------------------------------------------------------------
    # data_dict: per page container shared by is_ocr_needed() and predict()
    # ------------------------------------------------------------------

    def create_data(self, page, use_ocr=None, verbose=False, ocr_func=None,
                    ocr_need_iou_threshold=0.8):
        """Build the per page data_dict used by is_ocr_needed() and predict().

        Everything that is derived from the page before the neural network
        is stored here, together with (lazily) the stage 1 outputs. Passing
        the same data_dict to is_ocr_needed() and then to predict() runs the
        stage 1 network only once per page.

        Keys follow the BoxRFDGNN data_dict where they exist:
            bboxes       (N, 4) float32 line bboxes in page units
                         (PDF points for a PDF page, pixels for an image)
            text         list of N line texts
            image        BGR uint8 source image the crops are cut from
            image_scale  pixels of image per page unit (render_scale)
            page_size    (w, h) of the page in the units of bboxes
        CNN4GNN specific keys:
            model_image  (H, W) float32 model input
            bboxes_px    (N, 4) bboxes in model input pixels
            bboxes_src   (N, 4) bboxes in source image pixels, or None
            source_size  (w, h) of the page or image, used to check that a
                         data_dict belongs to the page given to predict()
            stage1       dict of stage 1 outputs, None until computed
            from_ocr     True when the boxes and texts come from OCR (image
                         input or a PDF page read with use_ocr), False when
                         they come from the PDF text layer

        The data_dict is meant to live for one page only: stage1 holds the
        full set of stage 1 tensors.

        Args:
            page    : pymupdf.Page or np.ndarray (H, W, 3) uint8 BGR image.
                      An image is always read with OCR (self.ocr_func).
            ocr_func: OCR for this call only, same contract as the
                      constructor argument. None uses self.ocr_func.
            use_ocr : for a PDF page: None (default) = use the text layer;
                      'auto' = use OCR (self.ocr_func) when is_ocr_needed()
                      is True, or, when it is unavailable, when the page has
                      no text layer; 'always' = always use OCR, the text
                      layer is ignored. The OCR input is the full
                      resolution source render; the boxes are converted back
                      to PDF points, so the result looks like a page with a
                      text layer. 'auto' runs stage 1 here (kept in
                      data['stage1'], so predict() does not repeat it).
                      False and True are accepted as None and 'auto'.
            ocr_need_iou_threshold : in auto mode run OCR if the text mask
                      IoU is below 1 - ocr_need_iou_threshold.
        """
        ocr_mode = normalize_use_ocr(use_ocr)
        hooks = self.hooks
        if hooks.has('pre_create_data'):
            pre = HookContext(
                model=self, page=page, use_ocr=ocr_mode, ocr_func=ocr_func,
                verbose=verbose,
                ocr_need_iou_threshold=ocr_need_iou_threshold)
            hooks.emit('pre_create_data', pre)
            ocr_mode = normalize_use_ocr(pre.use_ocr)
            ocr_func = pre.ocr_func
            ocr_need_iou_threshold = pre.ocr_need_iou_threshold
        if isinstance(page, np.ndarray):
            bgr_img = page
            bboxes_px, bboxes_pt, texts = self._extract_bboxes_ocr(
                bgr_img, ocr_func)
            h_img, w_img = bgr_img.shape[:2]
            return self._post_create_data(page, {
                'bboxes'     : bboxes_pt,
                'text'       : texts,
                'image'      : bgr_img,
                'image_scale': 1.0,
                'page_size'  : (float(w_img), float(h_img)),
                'model_image': self._image_to_array(bgr_img),
                'bboxes_px'  : bboxes_px,
                'bboxes_src' : None,
                'source_size': (float(w_img), float(h_img)),
                'stage1'     : None,
                'from_ocr'   : True,
            })

        # Normalize /Rotate so coordinates and rendering are upright
        # (PDF only; same call as in the dataset class).
        if getattr(page, 'rotation', 0):
            page.remove_rotation()
        prep = self._prepare_page(page)
        page_size = (float(page.rect.width), float(page.rect.height))
        data = {
            'bboxes'     : prep['bboxes_pt'],
            'text'       : prep['texts'],
            'image'      : prep['src'],
            'image_scale': self.render_scale,
            'page_size'  : page_size,
            'model_image': prep['image'],
            'bboxes_px'  : prep['bboxes_px'],
            'bboxes_src' : prep['bboxes_src'],
            'source_size': page_size,
            'stage1'     : None,
            'from_ocr'   : False,
        }

        # OCR instead of the text layer, see use_ocr. OCR runs on the full
        # resolution source render and the boxes are converted to the usual
        # coordinates, so everything else in data (page_size, image,
        # image_scale, model_image) stays as it is.
        # Errors of ocr_func are not caught.
        do_ocr = False
        if ocr_mode == 'always':
            do_ocr = True
        elif ocr_mode == 'auto':
            needed = self.is_ocr_needed(data, ocr_need_iou_threshold)
            do_ocr = (len(data['bboxes_px']) == 0 if needed is None
                      else needed)
        if do_ocr:
            if verbose:
                print(f'[CNN4GNN] OCR instead of the text layer '
                      f'(use_ocr={ocr_mode}) ...')
            bboxes_px, bboxes_pt, texts, bboxes_src = (
                self._extract_bboxes_ocr_page(prep['src'], page_size,
                                              ocr_func))
            data.update({
                'bboxes'    : bboxes_pt,
                'text'      : texts,
                'bboxes_px' : bboxes_px,
                'bboxes_src': bboxes_src,
                'from_ocr'  : True,
            })
        return self._post_create_data(page, data)

    def _post_create_data(self, page, data):
        """Emit post_create_data; the hooks may change ctx.data (for example
        with ctx.set_nodes, or by adding data['spans'])."""
        hooks = self.hooks
        if not hooks.has('post_create_data'):
            return data
        ctx = HookContext(model=self, page=page, data=data)
        hooks.emit('post_create_data', ctx)
        return ctx.data

    def set_nodes(self, data, bboxes_pt, texts):
        """Return a copy of data whose line nodes are bboxes_pt and texts.

        bboxes_pt : (N, 4) boxes in the units of data['bboxes'] (PDF points
                    for a PDF page, pixels for an image).
        texts     : list of N strings.
        The model input pixels and the source pixels are recomputed with the
        same scale factors as the text layer path. data itself is not changed;
        the stage 1 cache is shared because stage 1 depends on the image only.
        """
        bboxes_pt = np.asarray(bboxes_pt, dtype=np.float32).reshape(-1, 4)
        if len(texts) != len(bboxes_pt):
            raise ValueError(f'[CNN4GNN] set_nodes: {len(texts)} texts for '
                             f'{len(bboxes_pt)} boxes')
        pw, ph = data['page_size']
        sx, sy = self.img_w / pw, self.img_h / ph
        px = bboxes_pt * np.array([sx, sy, sx, sy], dtype=np.float32)
        if data.get('bboxes_src') is None:
            src = None
        else:
            sh, sw = data['image'].shape[:2]
            ux, uy = sw / pw, sh / ph
            src = bboxes_pt * np.array([ux, uy, ux, uy], dtype=np.float32)
        new = dict(data)
        new.update({'bboxes': bboxes_pt, 'text': list(texts),
                    'bboxes_px': px.astype(np.float32), 'bboxes_src': src})
        # style spans belong to the old nodes; a style hook of a later
        # priority fills them again
        new.pop('spans', None)
        return new

    def _check_data_matches(self, data, page):
        """Raise ValueError when data_dict was not made from this page."""
        if isinstance(page, np.ndarray):
            size = (float(page.shape[1]), float(page.shape[0]))
        else:
            size = (float(page.rect.width), float(page.rect.height))
        sw, sh = data['source_size']
        if abs(sw - size[0]) > 1e-3 or abs(sh - size[1]) > 1e-3:
            raise ValueError(
                f'[CNN4GNN] data_dict was made for a {sw:g}x{sh:g} page but '
                f'predict() got a {size[0]:g}x{size[1]:g} page')

    # ------------------------------------------------------------------
    # OCR need detection (text segmentation of stage 1 vs line bboxes)
    # ------------------------------------------------------------------

    def _ensure_stage1(self, data):
        """Stage 1 outputs of this data_dict, running stage 1 once if needed."""
        s1 = data.get('stage1')
        if s1 is None:
            image_np = np.asarray(data['model_image'],
                                  dtype=np.float32)[np.newaxis, np.newaxis]
            s1 = self.run_stage1(image_np)
            data['stage1'] = s1
        return s1

    def text_mask_iou(self, data_dict, text_thresh=0.5):
        """IoU between the line bbox mask and the text segmentation mask.

        Both masks are built at page resolution (one pixel per page unit):
        the bbox mask from data_dict['bboxes'], the text mask from the stage 1
        output text_pred (sigmoid probability, (1, H, W)) thresholded at
        text_thresh and resized with nearest neighbour. Both masks empty
        gives 1.0.

        Runs stage 1 when data_dict has no stage1 yet.

        Returns:
            float IoU, or None when the stage 1 model has no text_pred
            output.
        """
        s1 = self._ensure_stage1(data_dict)
        text_pred = s1.get('text_pred')
        if text_pred is None or np.asarray(text_pred).size == 0:
            return None

        prob = np.asarray(text_pred, dtype=np.float32)
        prob = prob.reshape(-1, prob.shape[-2], prob.shape[-1])[0]

        page_w, page_h = data_dict['page_size']
        W = max(1, int(np.ceil(page_w)))
        H = max(1, int(np.ceil(page_h)))

        bbox_mask = np.zeros((H, W), dtype=np.bool_)
        for x0, y0, x1, y1 in np.asarray(
                data_dict['bboxes'], dtype=np.float32).reshape(-1, 4):
            r0 = max(0, int(y0))
            r1 = min(H, int(np.ceil(y1)))
            c0 = max(0, int(x0))
            c1 = min(W, int(np.ceil(x1)))
            if r1 > r0 and c1 > c0:
                bbox_mask[r0:r1, c0:c1] = True

        feat_h, feat_w = prob.shape
        if feat_h != H or feat_w != W:
            row_idx = (np.arange(H) * feat_h / H).astype(np.int32)
            col_idx = (np.arange(W) * feat_w / W).astype(np.int32)
            prob = prob[np.ix_(row_idx, col_idx)]
        text_mask = prob >= text_thresh

        intersection = np.count_nonzero(bbox_mask & text_mask)
        union        = np.count_nonzero(bbox_mask | text_mask)
        return float(intersection / union) if union > 0 else 1.0

    def is_ocr_needed(self, data_dict, iou_threshold=0.8):
        """Estimate whether the page needs OCR.

        Compares the PDF line bboxes with the text segmentation of the model
        (see text_mask_iou). Also catches pages whose text layer is only
        partly extracted.

        Runs stage 1 when data_dict has no stage1 yet; predict() reuses it.

        Args:
            data_dict     : from create_data() for this page.
            iou_threshold : run OCR if IoU < 1 - iou_threshold.
                            Higher values request OCR less often.

        Returns:
            True  -- low overlap, the page likely needs OCR.
            False -- enough overlap.
            None  -- unavailable (the stage 1 model has no text_pred).
        """
        iou = self.text_mask_iou(data_dict)
        if iou is None:
            return None
        return bool(iou < 1.0 - iou_threshold)

    def is_page_ocr_needed(self, data_dict=None, iou_threshold=0.8):
        """Same as is_ocr_needed(); the name used by BoxRFDGNN."""
        if data_dict is None:
            return None
        return self.is_ocr_needed(data_dict, iou_threshold)

    def is_image_page(self, page):
        """Compatibility stub for the BoxRFDGNN interface.

        CNN4GNN has no separate image page detector, so this always returns
        False.
        """
        return False

    # ------------------------------------------------------------------
    # Table grid
    # ------------------------------------------------------------------

    def _sort_groups(self, groups, page_width):
        """Groups in reading order (DefaultSorter).

        page_width is the page width in the units of group_bbox (points), so
        image inputs work too: DefaultSorter only reads page.rect.width.
        """
        if not groups:
            return groups
        sorter = getattr(self, 'sorter', None)
        if sorter is None:
            sorter = self.sorter = DefaultSorter()

        class _PageWidth:
            rect = type('R', (), {'width': float(page_width)})()

        order = sorter.sort(_PageWidth, groups, groups)
        return [groups[i] for i in order]

    def load_table_model(self, onnx_path=None, model_yaml=None,
                         **table_kwargs):
        """Load CNN4GNNTable and select table_model_type 'ViGraphTable'.

        Without this call the default model is loaded on the first table.
        Call it to load early, or to use another model.

        Args:
            onnx_path    : logical identifier of the table session.
            model_yaml   : inference configuration for the table model.
            table_kwargs : decoder options passed to CNN4GNNTable.
                           split_tables=False
                           (a model with the same_table channel) keeps one
                           grid per box, the behaviour before multi table
                           support.

        Returns the CNN4GNNTable instance (also kept in self.table_model).
        """
        default_onnx = onnx_path is None
        if default_onnx:
            onnx_path = DEFAULT_TABLE_ONNX_PATH
        if model_yaml is None and default_onnx:
            model_yaml = DEFAULT_TABLE_YAML_PATH
        if model_yaml is not None and not os.path.exists(model_yaml):
            raise FileNotFoundError(model_yaml)
        self.table_model = self._table_class(
            onnx_path, model_yaml=model_yaml, session_factory=self._session_factory,
            table_ops=self.table_ops,
            **table_kwargs)
        self.table_model_type = 'ViGraphTable'
        self._log(f'[CNN4GNN] Table model: {onnx_path}')
        return self.table_model

    def _extract_tables(self, groups, bboxes_pt, texts, page=None, data=None):
        """Fill table_grid (always None) and table_cells of every table group.

        ViGraphTable (CNN4GNNTable) works for every input; see
        _extract_tables_vigraph.

        Returns the list of groups. It is the input list itself, except that
        a table group in which ViGraphTable found several tables is replaced
        by one table group per table (see _split_table_group).
        """
        if getattr(self, 'table_model_type', None) is None:
            return groups                       # table recognition is off
        if not any(g.get('class_name') == 'table' for g in groups):
            return groups
        return self._extract_tables_vigraph(groups, bboxes_pt, texts,
                                            page, data)

    def _extract_tables_vigraph(self, groups, bboxes_pt, texts, page, data):
        """CNN4GNNTable on every table group.

        Input of the model:
          * PDF page with a text layer: table_model.predict(page, bbox). The
            model reads the text layer and renders the crop itself, as in
            its training data.
          * OCR page or image input: table_model.predict_nodes(...) with the
            page image (data['image'], data['image_scale']) and the boxes and
            texts that CNN4GNN has (OCR lines, in page units).

        group['table_grid']   : None (the model has no grid lines).
        group['table_cells']  : one CellInfo per table cell. bbox_idx and
                                bbox_indices are positions in
                                group['indicies'].
        group['table_result'] : raw result dict of CNN4GNNTable.predict
                                (n_rows, n_cols, header flags). Only set when
                                the model produced a result.

        Several tables in one detected box: a layout box can cover two or
        more neighbouring tables. When res['tables'] holds more than one
        table, the group is replaced by one group per table, in reading
        order (stacked tables top to bottom, side by side left to right).
        Each new group is a copy of the original with its own group_bbox,
        indicies, bboxes, table_cells and table_result (n_rows and n_cols of
        that table), and group['table_split'] = {'index': k, 'count': n}.
        Lines of the original group that no table node covers go to the
        nearest table, so no line is lost. A result with one table (or
        without 'tables', an older table model) is handled as before.

        Contract of the table model for several tables:
          res['tables'] : list of dict(node_ids, bbox, cells, n_rows, n_cols,
                          n_conflicts). node_ids index res['nodes_pt']; bbox
                          is in page units; cells are the decode cells of
                          that table with node ids of res['nodes_pt'].
          to_cell_infos(res, table_idx=k) : CellInfo list of table k.

        Returns the new list of groups.
        """
        table_model = self.table_model
        if table_model is None:
            table_model = self.load_table_model()     # lazy load
        from_text_layer = (page is not None
                           and not isinstance(page, np.ndarray)
                           and not (data or {}).get('from_ocr', False))
        bboxes_arr = np.asarray(bboxes_pt, dtype=np.float32).reshape(-1, 4)
        out = []
        for group in groups:
            if group.get('class_name') != 'table':
                out.append(group)
                continue
            group['table_grid']  = None
            group['table_cells'] = []
            if from_text_layer:
                res = table_model.predict(page, group['group_bbox'][:4])
            else:
                res = table_model.predict_nodes(
                    data['image'], data.get('image_scale', 1.0),
                    bboxes_arr, texts, group['group_bbox'][:4])
            if res is None:
                out.append(group)
                continue
            if len(res.get('tables') or []) > 1:
                parts = self._split_table_group(table_model, group, res,
                                                bboxes_arr)
                if parts:
                    out.extend(parts)
                    continue
            cells = table_model.to_cell_infos(res)
            self._remap_cell_indices(cells, res.get('nodes_pt'), group,
                                     bboxes_arr)
            group['table_cells']  = cells
            group['table_result'] = res
            out.append(group)
        return out

    @staticmethod
    def _node_to_group_lines(nodes_pt, group, bboxes_arr):
        """Line of group['indicies'] that every table node belongs to.

        A table node is assigned to the group line that covers most of its
        area (at least 50 percent).

        Returns (best, ok): best (n_nodes,) positions in group['indicies'],
        ok (n_nodes,) bool, False when no line covers the node enough. None
        when there is nothing to map.
        """
        local = list(group.get('indicies', []))
        if nodes_pt is None or not local:
            return None
        nodes = np.asarray(nodes_pt, dtype=np.float32).reshape(-1, 4)
        lines = bboxes_arr[local]
        # Slice only the query axis. Every node still compares with every
        # line in the original order, including ties at the 50% threshold.
        best = np.empty(len(nodes), dtype=np.intp)
        ok = np.empty(len(nodes), dtype=bool)
        for start in range(0, len(nodes), 128):
            chunk = nodes[start:start + 128]
            ix = (np.minimum(chunk[:, None, 2], lines[None, :, 2])
                  - np.maximum(chunk[:, None, 0], lines[None, :, 0]))
            iy = (np.minimum(chunk[:, None, 3], lines[None, :, 3])
                  - np.maximum(chunk[:, None, 1], lines[None, :, 1]))
            inter = np.clip(ix, 0, None) * np.clip(iy, 0, None)
            area  = np.maximum((chunk[:, 2] - chunk[:, 0])
                               * (chunk[:, 3] - chunk[:, 1]), 1e-6)
            cover = inter / area[:, None]
            indices = cover.argmax(axis=1)
            best[start:start + 128] = indices
            ok[start:start + 128] = cover[np.arange(len(chunk)), indices] >= 0.5
        return best, ok

    def _remap_cell_indices(self, cells, nodes_pt, group, bboxes_arr):
        """Convert node ids of CNN4GNNTable to positions in group['indicies'].

        A table node is assigned to the group line that covers most of its
        area (at least 50 percent). Nodes without such a line are dropped.
        bbox_idx is -1 when no node of the cell could be assigned.
        """
        mapping = self._node_to_group_lines(nodes_pt, group, bboxes_arr)
        if mapping is None:
            return
        best, ok = mapping
        n = len(best)
        for c in cells:
            mapped = sorted({int(best[i]) for i in c.bbox_indices
                             if 0 <= i < n and ok[i]})
            c.bbox_indices = mapped
            c.bbox_idx     = mapped[0] if mapped else -1

    @staticmethod
    def _table_reading_order(boxes):
        """Indices of table boxes in reading order. Two boxes whose vertical
        extents overlap by more than half of the smaller height are side by
        side (left first), otherwise they are stacked (upper first)."""
        def cmp(a, b):
            ba, bb = boxes[a], boxes[b]
            ov = min(ba[3], bb[3]) - max(ba[1], bb[1])
            h  = max(min(ba[3] - ba[1], bb[3] - bb[1]), 1e-6)
            k  = 0 if ov > 0.5 * h else 1          # 0: x decides, 1: y decides
            return (ba[k] > bb[k]) - (ba[k] < bb[k])
        return sorted(range(len(boxes)), key=functools.cmp_to_key(cmp))

    @staticmethod
    def _nearest_box(line, boxes):
        """Index of the box nearest to the center of a line box."""
        cx, cy = (line[0] + line[2]) * 0.5, (line[1] + line[3]) * 0.5
        best, best_d = 0, float('inf')
        for k, b in enumerate(boxes):
            dx = max(b[0] - cx, 0.0, cx - b[2])
            dy = max(b[1] - cy, 0.0, cy - b[3])
            d = dx * dx + dy * dy
            if d < best_d:
                best, best_d = k, d
        return best

    def _split_table_group(self, table_model, group, res, bboxes_arr):
        """One table group per table of res['tables'] (see
        _extract_tables_vigraph). Returns the list of new groups in reading
        order, or [] when the group cannot be split (no lines, or no table
        got a line)."""
        local = list(group.get('indicies', []))
        mapping = self._node_to_group_lines(res.get('nodes_pt'), group,
                                            bboxes_arr)
        if mapping is None:
            return []
        best, ok = mapping
        tables = res['tables']
        boxes = [list(map(float, t['bbox'])) for t in tables]
        n_nodes = len(best)

        # position in group['indicies'] -> table; the first table that holds
        # a node on the line owns it, a line without table node goes to the
        # nearest table so that no line of the group is lost
        owner = {}
        for k, t in enumerate(tables):
            for nid in t['node_ids']:
                if 0 <= nid < n_nodes and ok[nid]:
                    owner.setdefault(int(best[nid]), k)
        for p, li in enumerate(local):
            if p not in owner:
                owner[p] = self._nearest_box(bboxes_arr[li], boxes)
        members = [[] for _ in tables]
        for p in sorted(owner):
            members[owner[p]].append(p)

        order = [k for k in self._table_reading_order(boxes) if members[k]]
        if not order:
            return []
        base = {k: v for k, v in res.items() if k != 'tables'}
        parts = []
        for rank, k in enumerate(order):
            pos = members[k]
            idx = [local[p] for p in pos]
            lines = bboxes_arr[idx]
            g = dict(group)
            g['indicies'] = idx
            gb = list(group['group_bbox'])
            gb[:4] = [float(lines[:, 0].min()), float(lines[:, 1].min()),
                      float(lines[:, 2].max()), float(lines[:, 3].max())]
            g['group_bbox'] = gb
            g['bboxes'] = [[float(v) for v in bboxes_arr[i]] for i in idx]

            remap = {p: j for j, p in enumerate(pos)}
            cells = table_model.to_cell_infos(res, table_idx=k)
            for c in cells:
                mapped = sorted({remap[int(best[i])] for i in c.bbox_indices
                                 if 0 <= i < n_nodes and ok[i]
                                 and int(best[i]) in remap})
                c.bbox_indices = mapped
                c.bbox_idx     = mapped[0] if mapped else -1
            t = tables[k]
            g['table_grid']   = None
            g['table_cells']  = cells
            g['table_result'] = dict(base, cells=t['cells'],
                                     n_rows=t['n_rows'], n_cols=t['n_cols'],
                                     n_conflicts=t.get('n_conflicts', 0),
                                     table_index=k)
            g['table_split']  = {'index': rank, 'count': len(order)}
            parts.append(g)
        return parts

    # ------------------------------------------------------------------
    # Public: predict
    # ------------------------------------------------------------------

    def predict(self, page=None, verbose=False, data_dict=None, **kwargs):
        """Run layout analysis on a page or a BGR image.

        The call signature and the return values follow BoxRFDGNN.predict.

        Parameters
        ----------
        page          : pymupdf.Page  or  np.ndarray (H, W, 3) uint8 BGR.
                        The old keyword name page_or_image is still accepted.
        verbose       : bool
        data_dict     : result of create_data(page) for this same page. When
                        it already holds the stage 1 outputs (for example
                        after is_ocr_needed), stage 1 is not run again. None
                        builds a new one. A data_dict made for a page of a
                        different size raises ValueError.
        return_raw    : bool (kwarg) -- return a dict, see Returns.
        return_groups : bool (kwarg) -- return the group dicts instead of
                        det_result (the behaviour of the old CNN4GNN default).
        return_det    : bool (kwarg) -- also return the FCOS detections,
                        as a tuple (primary_result, fcos_results). With
                        return_raw the FCOS detections are stored under the
                        key fcos_results instead.
        return_logits : bool (kwarg) -- with return_raw, add node_logits,
                        edge_logits and bboxes_pt to the dict.
        edge_threshold: float (kwarg) -- override the instance default.
        ocr_func      : callable (kwarg) -- OCR for this call, instead of
                        self.ocr_func (used when data_dict is None).
        use_ocr       : None (default), 'auto' or 'always' (kwarg) -- OCR
                        for a PDF page instead of the text layer, see
                        create_data (used when data_dict is None).
        check_ocr_need : bool (kwarg) -- compute needs_ocr with
                        is_ocr_needed().
        ocr_need_iou_threshold : float (kwarg) -- IoU threshold for
                        check_ocr_need, default 0.8.
        logits_hook   : callable (kwarg) -- per-call override of
                        self.logits_hook.
        do_sort       : bool (kwarg, default True) -- with use_sort=True (the
                        constructor default) the groups are put in reading
                        order; False keeps the order of the first text node.
        filter_img_bboxes, expand_by_vectors : accepted for
                        BoxRFDGNN compatibility. They have no effect here:
                        the geometry post-processing is not applied.

        Returns
        -------
        return_raw=False : det_result, a list of [x1, y1, x2, y2, class_name]
                           (or the group dicts when return_groups=True).
        return_raw=True  : dict with the keys
                           det_result, groups, needs_ocr (None unless
                           check_ocr_need is set and available),
                           node_feat, edge_feat (inputs of the node and edge
                           heads, None when the model does not export them;
                           not comparable with the BoxRFDGNN embeddings),
                           node_bboxes, node_labels, node_scores,
                           edge_index (2, E), predicted_edge_labels (E,),
                           texts (the N line texts, same order as
                           node_bboxes), page_size (w, h) and from_ocr (True
                           when the lines come from OCR). groups, texts and
                           node_bboxes are what HTMLRenderer.fragment_from
                           needs.
        When the table model finds several tables in one table group (a
        layout box that covers neighbouring tables), the group is replaced by
        one group per table, in reading order, each with group['table_split']
        = {'index', 'count'}; groups, det_result and the HTML therefore list
        every table separately. Set split_tables=False in load_table_model()
        to keep one grid per box as before.
        Each table group has table_grid (always None) and table_cells when a
        table model is loaded. table_cells holds one CellInfo per table cell
        (see _extract_tables_vigraph), and a table group read with the table
        model also has table_result. Every group has bboxes, the line bboxes
        it contains.
        """
        if page is None:
            page = kwargs.pop('page_or_image', None)
        else:
            kwargs.pop('page_or_image', None)
        if page is None:
            raise TypeError('[CNN4GNN] predict() needs a page or an image')

        return_det     = kwargs.get('return_det',     False)
        return_raw     = kwargs.get('return_raw',     False)
        return_groups  = kwargs.get('return_groups',  False)
        edge_threshold = kwargs.get('edge_threshold', self.edge_threshold)
        use_ocr        = kwargs.get('use_ocr',        None)
        check_ocr_need = kwargs.get('check_ocr_need', False)
        ocr_need_iou_threshold = kwargs.get('ocr_need_iou_threshold', 0.8)
        # logits_hook: per-call override of self.logits_hook (see
        # _apply_logits_hook); None keeps the model output.
        logits_hook    = kwargs.get('logits_hook', self.logits_hook)

        if verbose and (kwargs.get('filter_img_bboxes')
                        or kwargs.get('expand_by_vectors')):
            print('[CNN4GNN] filter_img_bboxes and expand_by_vectors are '
                  'ignored by this model')

        is_image_input = isinstance(page, np.ndarray)

        # ------------------------------------------------------------------
        # 1. Page data (image, boxes, texts, cached stage 1)
        # ------------------------------------------------------------------
        if data_dict is None:
            data = self.create_data(
                page, use_ocr=use_ocr, verbose=verbose,
                ocr_func=kwargs.get('ocr_func'),
                ocr_need_iou_threshold=ocr_need_iou_threshold)
        else:
            data = data_dict
            self._check_data_matches(data, page)

        bboxes_px  = data['bboxes_px']
        bboxes_pt  = data['bboxes']
        texts      = data['text']
        bboxes_src = data['bboxes_src']
        image_np   = np.asarray(data['model_image'],
                                dtype=np.float32)[np.newaxis, np.newaxis]
        N = len(bboxes_px)

        # OCR need (runs stage 1 once and caches it in data)
        needs_ocr = None
        if check_ocr_need:
            needs_ocr = self.is_ocr_needed(data, ocr_need_iou_threshold)

        fin_extra = kwargs.get('_finalize_extra', ())
        do_finalize = kwargs.get('_finalize', True)
        if N == 0:
            outputs0 = (self._emit_finalize(page, data, [], extra=fin_extra,
                                            kwargs=kwargs)
                        if do_finalize else {})
            if return_raw:
                return {
                    'outputs':     outputs0,
                    'det_result':  [],
                    'groups':      [],
                    'needs_ocr':   needs_ocr,
                    'node_feat':   np.empty((0, 0), dtype=np.float32),
                    'edge_feat':   np.empty((0, 0), dtype=np.float32),
                    'node_bboxes': [],
                    'node_labels': np.zeros(0, dtype=np.int64),
                    'node_scores': np.zeros(0, dtype=np.float32),
                    'edge_index':  np.zeros((2, 0), dtype=np.int64),
                    'predicted_edge_labels': np.zeros(0, dtype=np.int64),
                    'texts':       [],
                    'page_size':   data['page_size'],
                    'from_ocr':    data.get('from_ocr', False),
                }
            if return_det:
                return [], []
            return []

        # ------------------------------------------------------------------
        # 2-3b. Edges, text pattern features, optional margin / nn_geo
        #       (shared with diagnose_gap through _build_stage2_inputs)
        # ------------------------------------------------------------------
        (edge_index, union_bboxes, text_patterns,
         margin_features, nn_geo_features) = self._build_stage2_inputs(
            bboxes_px, texts, bboxes_src)

        hooks = self.hooks
        ctx = HookContext(
            model=self, page=page, data=data, kwargs=kwargs,
            bboxes_px=bboxes_px, bboxes_pt=bboxes_pt, bboxes_src=bboxes_src,
            texts=texts, edge_index=edge_index, union_bboxes=union_bboxes,
            text_patterns=text_patterns, margin_features=margin_features,
            nn_geo_features=nn_geo_features, edge_threshold=edge_threshold)
        if hooks.has('pre_model'):
            hooks.emit('pre_model', ctx)
            data       = ctx.data
            bboxes_px  = ctx.bboxes_px
            bboxes_pt  = ctx.bboxes_pt
            bboxes_src = ctx.bboxes_src
            texts      = ctx.texts
            N          = len(bboxes_px)
            edge_index      = ctx.edge_index
            union_bboxes    = ctx.union_bboxes
            text_patterns   = ctx.text_patterns
            margin_features = ctx.margin_features
            nn_geo_features = ctx.nn_geo_features

        # ------------------------------------------------------------------
        # 4. model inference (see run_onnx). Stage 1 comes from the
        #    data_dict cache and runs only if it is not there yet.
        # ------------------------------------------------------------------
        stage1 = self._ensure_stage1(data)
        (node_logits, edge_logits,
         det_cls_np, det_reg_np, det_ctr_np, _feats) = self.run_onnx(
            image_np, bboxes_px, union_bboxes, edge_index, text_patterns,
            margin_features, nn_geo_features, return_features=True,
            stage1=stage1)

        ctx.node_logits  = node_logits
        ctx.edge_logits  = edge_logits
        ctx.edge_index   = edge_index
        ctx.node_head_in = _feats['node_head_in']
        ctx.edge_head_in = _feats['edge_head_in']
        ctx.det_cls, ctx.det_reg, ctx.det_ctr = (det_cls_np, det_reg_np,
                                                 det_ctr_np)
        # The logits_hook of the constructor / predict() is an adapter that
        # runs first in post_model (priority -1000).
        extra = ()
        if logits_hook is not None:
            extra = [(self._logits_hook_adapter(logits_hook), -1000,
                      'logits_hook_adapter')]
        if extra or hooks.has('post_model'):
            hooks.emit('post_model', ctx, extra=extra)
            node_logits = ctx.node_logits
            edge_logits = ctx.edge_logits

        if verbose:
            print(f'[CNN4GNN] {N} nodes, {edge_index.shape[1]} edges')

        # ------------------------------------------------------------------
        # 5-7. Node / edge decoding and grouping (shared with the cached
        #      logits path, see postprocess())
        # ------------------------------------------------------------------
        ctx.node_logits    = node_logits
        ctx.edge_logits    = edge_logits
        ctx.edge_threshold = edge_threshold
        if hooks.has('pre_postprocess'):
            hooks.emit('pre_postprocess', ctx)
            node_logits    = ctx.node_logits
            edge_logits    = ctx.edge_logits
            edge_threshold = ctx.edge_threshold

        (groups, node_labels, node_scores,
         edge_labels) = self._postprocess_full(
            node_logits, edge_logits, edge_index, bboxes_pt,
            edge_threshold=edge_threshold)

        ctx.groups = groups
        ctx.node_labels = node_labels
        ctx.node_scores = node_scores
        ctx.edge_labels = edge_labels
        if hooks.has('post_postprocess'):
            hooks.emit('post_postprocess', ctx)
            groups      = ctx.groups
            node_labels = ctx.node_labels
            node_scores = ctx.node_scores
            edge_labels = ctx.edge_labels

        if verbose:
            print(f'[CNN4GNN] {len(groups)} groups')

        # Attach the raw line bboxes merged into each group (same as
        # BoxRFDGNN), then the table grids.
        # Reading order (groups only; node level outputs are not affected).
        if getattr(self, 'use_sort', False) and kwargs.get('do_sort', True):
            groups = self._sort_groups(groups, data['page_size'][0])

        for g in groups:
            g['bboxes'] = [[float(v) for v in bboxes_pt[i]]
                           for i in g['indicies']]

        # A table group in which the table model found several tables is
        # replaced here by one group per table (see _extract_tables_vigraph).
        groups = self._extract_tables(groups, bboxes_pt, texts,
                                      page=page, data=data)

        ctx.groups = groups
        if hooks.has('post_table'):
            hooks.emit('post_table', ctx)
            groups = ctx.groups

        det_result = [g['group_bbox'][:4] + [g['class_name']] for g in groups]

        outputs = (self._emit_finalize(
            page, data, groups, extra=fin_extra, kwargs=kwargs,
            det_result=det_result, node_labels=node_labels,
            node_scores=node_scores, edge_labels=edge_labels,
            edge_index=edge_index) if do_finalize else {})

        # ------------------------------------------------------------------
        # 8. FCOS detection (only when requested)
        # ------------------------------------------------------------------
        fcos_results = None
        if return_det:
            fcos_results = decode_fcos(
                det_cls_np, det_reg_np, det_ctr_np,
                self.img_h, self.img_w,
                self.det_classes,
                score_thresh = self.det_score_thresh,
                nms_iou      = self.det_nms_iou,
            )
            # Scale detection bboxes to original page / image coordinates
            if is_image_input:
                H_orig, W_orig = page.shape[:2]
                sx_inv = W_orig / self.img_w
                sy_inv = H_orig / self.img_h
            else:
                sx_inv = page.rect.width  / self.img_w
                sy_inv = page.rect.height / self.img_h
            for d in fcos_results:
                b = d['bbox']
                d['bbox'] = [b[0]*sx_inv, b[1]*sy_inv,
                             b[2]*sx_inv, b[3]*sy_inv]

        # ------------------------------------------------------------------
        # Return
        # ------------------------------------------------------------------
        if return_raw:
            out = {
                'det_result':  det_result,
                'groups':      groups,
                'needs_ocr':   needs_ocr,
                # Inputs of the classification heads (None when the stage2
                # the model does not export them).
                'node_feat':   _feats['node_head_in'],
                'edge_feat':   _feats['edge_head_in'],
                'node_bboxes': np.asarray(bboxes_pt).tolist(),
                'node_labels': node_labels,
                'node_scores': node_scores,
                # edge_index: (2, E). predicted_edge_labels: (E,), 1 means
                # connected.
                'edge_index':  np.asarray(edge_index, dtype=np.int64),
                'predicted_edge_labels': edge_labels,
                'texts':       list(texts),
                'page_size':   data['page_size'],
                'from_ocr':    data.get('from_ocr', False),
            }
            if outputs:
                out['outputs'] = outputs
            if fcos_results is not None:
                out['fcos_results'] = fcos_results
            if kwargs.get('return_logits', False):
                # Raw stage2 outputs, for cache-vs-onnx diagnosis.
                out['node_logits'] = np.asarray(node_logits, dtype=np.float32)
                out['edge_logits'] = np.asarray(edge_logits, dtype=np.float32)
                out['bboxes_pt']   = np.asarray(bboxes_pt, dtype=np.float32)
            return out

        primary = groups if return_groups else det_result
        if return_det:
            return primary, fcos_results
        return primary

    # ------------------------------------------------------------------
    # Public: HTML of one page
    # ------------------------------------------------------------------

    def to_html(self, page, skip_header_footer=False, full_document=False,
                merge_spans=True, absorb_header_holes=True, title='Document',
                data_dict=None, groups=None, use_styles=True,
                **predict_kwargs):
        """HTML of one page: create_data, predict and HTMLRenderer in one call.

        Parameters
        ----------
        page                : pymupdf.Page or np.ndarray (H, W, 3) uint8 BGR.
        skip_header_footer  : True = page-header and page-footer groups are
                              left out. Default False.
        full_document       : False (default) = an HTML fragment, one
                              <div class="page">. True = a complete document
                              (<html> with a style block).
        merge_spans         : rowspan / colspan for cell level tables.
        absorb_header_holes : empty header columns are absorbed by the
                              nearest header cell (needs merge_spans).
        title               : <title> of the complete document.
        use_styles          : True (default) = inline styles of a PDF text
                              layer page (bold, italic, underline, strike,
                              mono, sup, highlight) as <strong> <em> <u> <s>
                              <code> <sup> <mark>, see styles.py. Table
                              cells are written without styles. OCR and
                              image pages have no styles. False = plain
                              text. A data_dict that already has 'spans'
                              (enable_styles) is used as it is; a data_dict
                              without them is not changed.
        data_dict, groups   : results of create_data(page) and of predict()
                              (return_groups) for this same page, to reuse
                              them. groups needs data_dict. None computes
                              them here.
        predict_kwargs      : passed to predict (edge_threshold, do_sort,
                              ...). use_ocr (None, 'auto', 'always') and
                              ocr_func are used by create_data. return_raw, return_det and
                              return_groups are ignored.

        A table group is written as a table when it has table_cells. Without
        table recognition (table_model_type None) or when nothing was
        recognized, its text is written as one paragraph.
        """
        block_attrs = predict_kwargs.pop('block_attrs', None)
        handler = html_handler(
            title=title, skip_header_footer=skip_header_footer,
            full_document=full_document, merge_spans=merge_spans,
            absorb_header_holes=absorb_header_holes, block_attrs=block_attrs)
        return self._to_output('html', handler, page, data_dict, groups,
                               predict_kwargs, use_styles=use_styles)

    def to_xml(self, page, skip_header_footer=False, pretty=True,
               data_dict=None, groups=None, **predict_kwargs):
        """XML of one page (sample schema, see outputs.xml_handler).

        Same data_dict / groups / predict_kwargs contract as to_html.
        """
        handler = xml_handler(skip_header_footer=skip_header_footer,
                              pretty=pretty)
        return self._to_output('xml', handler, page, data_dict, groups,
                               predict_kwargs)

    def _to_output(self, key, handler, page, data_dict, groups,
                   predict_kwargs, use_styles=False):
        """create_data, predict, then the finalize event with the default
        handler of key at priority DEFAULT_PRIORITY. A user hook of a lower
        priority number that writes outputs[key] replaces the default."""
        if groups is not None and data_dict is None:
            raise ValueError('[CNN4GNN] to_html needs data_dict together '
                             'with groups')
        use_ocr  = predict_kwargs.pop('use_ocr', None)
        ocr_func = predict_kwargs.pop('ocr_func', None)
        data = data_dict
        if data is None:
            data = self.create_data(
                page, use_ocr=use_ocr, ocr_func=ocr_func,
                ocr_need_iou_threshold=predict_kwargs.get(
                    'ocr_need_iou_threshold', 0.8))
        if groups is None:
            for k in ('return_raw', 'return_det', 'return_groups'):
                predict_kwargs.pop(k, None)
            groups = self.predict(page, data_dict=data, return_groups=True,
                                  _finalize=False, **predict_kwargs)
        if use_styles and 'spans' not in data:
            # style_hook replaces ctx.data by a copy, so the caller's
            # data_dict stays as it is. Doing it here (after every other
            # post_create_data hook) keeps the spans in line with the nodes.
            sctx = HookContext(model=self, page=page, data=data)
            style_hook(sctx)
            data = sctx.data
        outputs = self._emit_finalize(
            page, data, groups, kwargs=predict_kwargs,
            extra=[(handler, DEFAULT_PRIORITY, handler.__name__)])
        return outputs[key]
