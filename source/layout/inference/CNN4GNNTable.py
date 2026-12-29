"""ViGraph table structure inference.

MuRuntime provides the table session. The inference YAML supplies the
input dimensions, text granularity and edge settings. Coordinates use
the rendered page scale, which defaults to one pixel per PDF point.

predict() returns a dict:
    cells      list of dict(node_ids, bbox, row, col, row_span, col_span, text,
               column_header, row_header, row_section, fillable)
               bbox in page points; the four flags are bool, or None when the
               model has no flag head (train with graph.use_flags: true)
    n_rows, n_cols, n_conflicts
    n_nodes    number of text nodes used

to_cell_infos(res) converts that to a list of table_grid_types.CellInfo, one
per table cell (not per text node), the form the markdown / html generators
read from group['table_cells'].  predict_cells() does both.  There is no grid
line prediction: store group['table_grid'] = None.
"""

from __future__ import annotations

import os
import time

import numpy as np

from .. import table_util as tu
from .._table_pixels import resize_linear
from .._table_graph import TableGraph


# order of the flag head outputs = Docling flags of the training labels
HEADER_FLAGS = ('column_header', 'row_header', 'row_section', 'fillable')


def _load_model_yaml(path):
    import yaml
    with open(path, 'r') as f:
        y = yaml.safe_load(f) or {}
    return y.get('model', {}) or {}, y.get('data', {}) or {}


class CNN4GNNTable(TableGraph):
    def __init__(self, onnx_path, model_yaml=None, render_scale=1.0,
                 thr_cell=0.5, thr_row=0.5, thr_col=0.5, thr_flag=0.5,
                 granularity=None,
                 diagnose=False, merge_cols=True, col_merge_overlap=0.5,
                 trim_cols=True, vote_flags=True, flag_vote_min_cells=3,
                 split_tables=True, thr_table=0.5, min_table_nodes=4,
                 use_row_header=False, *, session_factory, table_ops=tu):
        """onnx_path   : logical model identifier for the table session.
        model_yaml  : table inference configuration.
        thr_cell/row/col : edge probability thresholds of the decoder.
        thr_flag    : a header flag is set for a cell when the mean flag
                      probability of its nodes is above this value.
        granularity : override of the node granularity (default from yaml).

        merge_cols  : True (default) = column clusters that the candidate graph never
                      compared are merged when they cannot collide and lie in the
                      same horizontal band (table_util._merge_sparse_columns).
                      False = the grid exactly as the model's edges give it.
        col_merge_overlap : minimum horizontal overlap of two such columns.
        trim_cols   : True (default) = columns that no single column cell lies in (only
                      spanning cells reach into them: a span that is one too wide at
                      the table edge, or a ghost column started by a spanning header)
                      are removed (table_util._trim_empty_cols).  Also a
                      group header column (one header cell above a dense body, span 1)
                      is removed; its header spans the columns under it
                      (table_util._drop_header_ghost_cols).
        vote_flags  : True (default) = column_header is decided per row and row_header
                      per column by the mean cell probability of the line (a cell
                      belongs to the line of its anchor, spans are not weighted;
                      table_util.vote_header_flags).  Lines with fewer than
                      flag_vote_min_cells cells keep the decision of each cell.
        use_row_header : False (default) = the row_header flag of the model is not
                      used: row_header is False for every cell, so the left column
                      is not written as <th>.  Only column_header (the header row at
                      the top) marks header cells.  True = row_header is decided by
                      the model.  The probability stays in res debug (flag_prob).
        split_tables : True (default) = a box that covers several neighbouring tables
                      is split with the same_table output of the model: res['tables']
                      then holds one entry per table (cells, n_rows, n_cols, bbox in
                      page units) and the top level cells / n_rows / n_cols are those of
                      the largest table.  A model without the same_table output, or a
                      box with one table, gives the same result as before.  False = one
                      grid per box.
        thr_table   : same_table probability threshold of the split.
        min_table_nodes : a group of fewer nodes is joined to the nearest table.
        diagnose    : True = predict() also keeps what is needed to study the grid
                      post processing: res['debug'] (nodes, texts, edges,
                      probabilities, spans, flags) and res['diagnostics']
                      (column and row facts, see table_util.axis_diagnostics).
                      diagnostics_text() and dump_diagnostics() use them.

        After every predict(), self.last_timing holds the time of the steps
        (see predict)."""
        if model_yaml is None:
            model_yaml = os.path.join(os.path.dirname(os.path.abspath(onnx_path)), 'model.yaml')
        mcfg, data = _load_model_yaml(model_yaml)
        table = data.get('table', {}) or {}
        d = tu.TABLE_INPUT_DEFAULTS

        def get(key):
            if key in table:
                return table[key]
            if key in data:
                return data[key]
            return d[key]

        self.image_size = tuple(int(v) for v in get('image_size'))      # (width, height)
        self.vertical_gap = float(get('vertical_gap'))
        self.granularity = granularity or get('node_granularity')
        self.candidate_mode = get('candidate_mode')
        self.k_side = int(get('k_side'))
        self.band_thr = float(get('band_thr'))
        self.min_inside = float(get('min_inside'))
        self.max_nodes = int(get('max_nodes'))
        self.render_scale = float(render_scale)
        self.table_ops = table_ops
        self.thr = (float(thr_cell), float(thr_row), float(thr_col))
        self.thr_flag = float(thr_flag)
        self.merge_cols = bool(merge_cols)
        self.col_merge_overlap = float(col_merge_overlap)
        self.trim_cols = bool(trim_cols)
        self.vote_flags = bool(vote_flags)
        self.use_row_header = bool(use_row_header)
        self.flag_vote_min_cells = int(flag_vote_min_cells)
        self.split_tables = bool(split_tables)
        self.thr_table = float(thr_table)
        self.min_table_nodes = int(min_table_nodes)

        self.onnx_path = onnx_path
        self.diagnose = bool(diagnose)
        self.last_result = None
        self.last_timing = None
        self.session = session_factory(onnx_path)
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        for need in ('image', 'bboxes', 'edge_index', 'text_patterns', 'edge_feat'):
            if need not in self.input_names:
                raise ValueError(f'{onnx_path}: input {need} missing, got {self.input_names}')
        self.in_ch = int(mcfg.get('backbone', {}).get('in_ch', 1))
        self.edge_use_between = bool(
            (mcfg.get('stage2', {}).get('geo_feat', {}) or {}).get('edge_use_between', True))

    # ------------------------------------------------------------------
    # input construction
    # ------------------------------------------------------------------

    def _render_crop(self, page, box):
        """Return the rendered crop in BGR or single-channel grayscale."""
        try:
            import pymupdf
        except ImportError:
            import fitz as pymupdf
        s = self.render_scale
        x1, y1, x2, y2 = box
        pix = page.get_pixmap(matrix=pymupdf.Matrix(s, s),
                              clip=pymupdf.Rect(x1 / s, y1 / s, x2 / s, y2 / s), alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 1:
            img = img[:, :, 0]
        else:
            img = img[:, :, 2::-1]
        if img.shape[0] != y2 - y1 or img.shape[1] != x2 - x1:
            img = resize_linear(img, (x2 - x1, y2 - y1))
        return img

    def build_inputs(self, page, table_bbox):
        """Model inputs of one table of a pymupdf page.  table_bbox in page
        points.  The text nodes are those of the text layer of the page
        (tu.page_text_nodes) and the crop is rendered from the page.
        See _build_inputs for the result."""
        if getattr(page, 'rotation', 0):
            page.remove_rotation()
        s = self.render_scale
        return self._build_inputs(
            table_bbox, s, (page.rect.width * s, page.rect.height * s),
            lambda: tu.page_text_nodes(page, self.granularity, with_directions=True),
            lambda box: self._render_crop(page, box))

    def build_inputs_from_nodes(self, image_bgr, image_scale, boxes, texts,
                                table_bbox):
        """Same as build_inputs for a page given as an image plus text nodes:
        an OCR page, a scanned image, or any page whose text does not come
        from a text layer.

        image_bgr   : BGR or grayscale uint8 image of the whole page.
        image_scale : pixels of image_bgr per page unit (1.0 when the page
                      units are the pixels of the image).
        boxes       : (N, 4) text node boxes [x1, y1, x2, y2] in page units.
                      They should have the granularity of the training data
                      (self.granularity), normally line boxes.
        texts       : list of N str.
        table_bbox  : [x1, y1, x2, y2] in page units.
        Returns None when there is nothing to predict, like build_inputs."""
        image = np.asarray(image_bgr)
        if image.ndim == 3:
            image = image[:, :, 0] if image.shape[2] == 1 else image[:, :, :3]
        h, w = image.shape[:2]
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        texts = list(texts)
        if len(boxes) != len(texts):
            raise ValueError('boxes and texts differ in length: %d, %d'
                             % (len(boxes), len(texts)))
        if len(boxes) < 2:
            return None

        def get_crop(box):
            x1, y1, x2, y2 = box
            crop = image[y1:y2, x1:x2]
            if crop.shape[0] != y2 - y1 or crop.shape[1] != x2 - x1:
                crop = resize_linear(crop, (x2 - x1, y2 - y1))
            return np.ascontiguousarray(crop)

        return self._build_inputs(table_bbox, float(image_scale), (w, h),
                                  lambda: (boxes, texts, {}), get_crop)

    def decode(self, inputs, outputs):
        """Edge logits + spans -> cells with texts (one entry of dec['tables'] per table)."""
        bboxes, ei = inputs['bboxes'], inputs['edge_index']
        dec, probs, span = self._decode_structure(inputs, outputs)
        nodes_pt, texts = inputs['nodes_pt'], inputs['texts']
        directions = inputs.get('directions')
        flag_logits = outputs.get('flag_logits')
        if flag_logits is not None:
            flag_prob = 1.0 / (1.0 + np.exp(-flag_logits))                 # (N, 4)
        tables = dec.get('tables') or [dec]
        seen = set()
        for t in tables:
            cells = t['cells']
            for cell in cells:
                ids = cell['node_ids']
                # Only rotate the ordering axes for a cell with a common writing
                # direction. Keep model tensors and PDF coordinates unchanged.
                direction = directions[ids[0]] if directions else None
                if direction and not all(directions[i] == direction for i in ids):
                    direction = None
                cell['text'] = join_reading_order(
                    nodes_pt[ids], [texts[i] for i in ids], direction=direction)
                cell['bbox'] = [float(v) for v in (nodes_pt[ids][:, 0].min(), nodes_pt[ids][:, 1].min(),
                                                   nodes_pt[ids][:, 2].max(), nodes_pt[ids][:, 3].max())]
            cprob = None
            if flag_logits is not None:
                cprob = np.array([[flag_prob[c['node_ids'], k].mean() for k in range(len(HEADER_FLAGS))]
                                  for c in cells]).reshape(-1, len(HEADER_FLAGS))
            voted = None
            if cprob is not None and self.vote_flags and len(cells):
                voted = tu.vote_header_flags(cells, cprob[:, :2], self.thr_flag,
                                             self.flag_vote_min_cells)
            for i, cell in enumerate(cells):
                for k, name in enumerate(HEADER_FLAGS):
                    if cprob is None:
                        cell[name] = None
                    elif name == 'row_header' and not self.use_row_header:
                        cell[name] = False
                    elif voted is not None and k < 2:
                        cell[name] = bool(voted[i, k])
                    else:
                        cell[name] = bool(cprob[i, k] > self.thr_flag)
            seen.add(id(cells))
            # table bbox in page units (the decoder one is in model units)
            if t is not dec and t.get('node_ids'):
                pts = nodes_pt[t['node_ids']]
                t['bbox'] = [float(pts[:, 0].min()), float(pts[:, 1].min()),
                             float(pts[:, 2].max()), float(pts[:, 3].max())]
        if id(dec['cells']) not in seen:         # top level cells are a copy: decorate them too
            raise RuntimeError('decode_table: top level cells are not part of tables')
        dec['n_nodes'] = int(len(bboxes))
        dec['nodes_pt'] = np.asarray(nodes_pt, dtype=np.float32)   # page points
        if self.diagnose:
            dec['debug'] = {
                'nodes_pt': np.asarray(nodes_pt).tolist(), 'texts': list(texts),
                'bboxes_input': np.asarray(bboxes).tolist(),
                'edge_index': np.asarray(ei).tolist(), 'edge_probs': probs.tolist(),
                'span_pred': span.tolist(),
                'flag_prob': None if flag_logits is None else flag_prob.tolist(),
                'thresholds': {'cell': self.thr[0], 'row': self.thr[1], 'col': self.thr[2],
                               'flag': self.thr_flag, 'merge_cols': self.merge_cols,
                               'col_merge_overlap': self.col_merge_overlap,
                               'trim_cols': self.trim_cols, 'vote_flags': self.vote_flags,
                               'use_row_header': self.use_row_header,
                               'flag_vote_min_cells': self.flag_vote_min_cells},
            }
            dec['diagnostics'] = {
                'col': tu.axis_diagnostics(dec['cells'], ei, probs, 'col'),
                'row': tu.axis_diagnostics(dec['cells'], ei, probs, 'row'),
            }
        return dec

    def _attach_fast_cells(self, dec, inputs, outputs):
        """Decorate indexed cells with PDF text, writing directions and headers."""
        pts, texts = inputs["nodes_pt"], inputs["texts"]
        directions = inputs.get("directions")
        flags = 1.0 / (1.0 + np.exp(-outputs["flag_logits"]))
        for part in dec.get("tables") or [dec]:
            cells = part["cells"]
            cp = np.empty((len(cells), len(HEADER_FLAGS)), dtype=flags.dtype)
            for i, cell in enumerate(cells):
                ids = cell["node_ids"]
                if len(ids) == 1:
                    j = ids[0]
                    cell["text"] = texts[j].strip()
                    cell["bbox"] = pts[j].tolist()
                    cp[i] = flags[j]
                else:
                    boxes = pts[ids]
                    words = [texts[j] for j in ids]
                    direction = directions[ids[0]] if directions else None
                    if direction and all(directions[j] == direction for j in ids):
                        cell["text"] = join_reading_order(boxes, words, direction=direction)
                    else:
                        cell["text"] = join_reading_order(boxes, words)
                    cell["bbox"] = _cell_bounds(boxes)
                    cp[i] = [flags[ids, k].mean() for k in range(len(HEADER_FLAGS))]
            labels = cp > self.thr_flag
            if self.vote_flags and cells:
                labels[:, :2] = tu.vote_header_flags(
                    cells, cp[:, :2], self.thr_flag, self.flag_vote_min_cells
                )
            if not self.use_row_header:
                labels[:, 1] = False
            for cell, row in zip(cells, labels.tolist()):
                cell.update(zip(HEADER_FLAGS, row))
            if part is not dec and part.get("node_ids"):
                part["bbox"] = _cell_bounds(pts[part["node_ids"]])
        dec["n_nodes"] = len(inputs["bboxes"])
        dec["nodes_pt"] = np.asarray(pts, dtype=np.float32)
        return dec


    def predict(self, page, table_bbox):
        """Structure of the table in table_bbox (page points) of a pymupdf page.
        Returns None if there is nothing to predict (see build_inputs).

        The result dict also holds
            timing : seconds of each step: nodes, render, cand_edges,
                     text_feat, edge_feat, margin, nn_geo (input
                     preparation, summed in prep), onnx (inference time, legacy key), decode, total
            n_nodes, n_edges
            nodes_pt : (N, 4) boxes of the nodes used, in page units
        The same timing dict is kept in self.last_timing."""
        t_all = time.perf_counter()
        return self._predict_inputs(self.build_inputs(page, table_bbox), t_all)

    def predict_nodes(self, image_bgr, image_scale, boxes, texts, table_bbox):
        """predict() for a page given as an image plus text nodes (see
        build_inputs_from_nodes). The result has the same form."""
        t_all = time.perf_counter()
        inputs = self.build_inputs_from_nodes(image_bgr, image_scale, boxes,
                                              texts, table_bbox)
        return self._predict_inputs(inputs, t_all)

    def _predict_inputs(self, inputs, t_all):
        if inputs is None:
            self.last_timing = None
            return None
        tm = dict(inputs['timing'])
        tm['prep'] = sum(tm.values())
        t0 = time.perf_counter()
        outputs = self.run(inputs['feed'])
        tm['onnx'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        res = self.decode(inputs, outputs)
        tm['decode'] = time.perf_counter() - t0
        tm['total'] = time.perf_counter() - t_all
        tm['n_nodes'] = int(len(inputs['bboxes']))
        tm['n_edges'] = int(inputs['edge_index'].shape[1])
        res['timing'] = tm
        res['n_edges'] = tm['n_edges']
        self.last_timing = tm
        self.last_result = res
        return res

    @staticmethod
    def diagnostics_text(res):
        """Text report of res['diagnostics'] (diagnose=True): the columns and
        rows of the grid, the evidence between neighbouring ones and the pairs
        that a merge rule could combine."""
        dg = res.get('diagnostics')
        if not dg:
            return ''
        out = ['grid %d rows x %d cols, %d cells, %d conflicts'
               % (res['n_rows'], res['n_cols'], len(res['cells']), res.get('n_conflicts', 0))]
        if res.get('col_merges'):
            out.append('columns merged (never compared by the model, same band, no shared row): '
                       + ', '.join('%d+%d' % tuple(m) for m in res['col_merges'])
                       + '  (column numbers before merging)')

        def rng(v):
            if not v:
                return '-'
            parts, s, p = [], v[0], v[0]
            for x in v[1:] + [None]:
                if x is not None and x == p + 1:
                    p = x
                    continue
                parts.append(str(s) if s == p else '%d-%d' % (s, p))
                if x is not None:
                    s = p = x
            return ','.join(parts)

        for axis, name, unit in (('col', 'columns', 'x'), ('row', 'rows', 'y')):
            d = dg[axis]
            out.append('%s: %d' % (name, len(d['lines'])))
            out.append('  idx cells nodes  %s_from  %s_to  %s  first cell' % (unit, unit,
                       'rows' if axis == 'col' else 'cols'))
            for ln in d['lines']:
                if not ln['n_cells']:
                    out.append('  %3d    0' % ln['index'])
                    continue
                out.append('  %3d %5d %5d %8.1f %8.1f  %s  %s' % (
                    ln['index'], ln['n_cells'], ln['n_nodes'], ln['lo'], ln['hi'],
                    rng(ln['occupied']), ln['text'][:28]))
            out.append('  neighbours: observed edges / node pairs, mean max of p(same_%s), '
                       'shared %s, extent overlap' % (axis, 'rows' if axis == 'col' else 'cols'))
            for p in d['pairs']:
                pm = '  n/a ' if p['p_mean'] is None else '%.2f %.2f' % (p['p_mean'], p['p_max'])
                out.append('  %3d-%-3d %4d / %-6d %s  shared %d  overlap %.2f'
                           % (p['a'], p['b'], p['obs'], p['possible'], pm, p['shared'], p['overlap']))
            if axis == 'col':
                out.append('  merge candidates (no shared row, extent overlap >= 0.3):')
                for p in d['merge_candidates']:
                    la, lb = d['lines'][p['a']], d['lines'][p['b']]
                    pm = 'unobserved' if p['p_mean'] is None else 'p_mean %.2f (%d edges)' % (p['p_mean'], p['obs'])
                    out.append('    %d-%d  cells %d+%d  overlap %.2f  %s'
                               % (p['a'], p['b'], la['n_cells'], lb['n_cells'], p['overlap'], pm))
                if not d['merge_candidates']:
                    out.append('    none')
        return '\n'.join(out)

    @staticmethod
    def dump_diagnostics(res, path, extra=None):
        """Write res (cells, debug arrays, diagnostics) as one json file so
        the table can be studied offline."""
        import json
        keep = {k: res[k] for k in ('cells', 'n_rows', 'n_cols', 'n_conflicts', 'col_merges', 'n_nodes',
                                    'n_edges', 'timing', 'debug', 'diagnostics', 'tables') if k in res}
        dbg = keep.get('debug')
        if dbg:                                  # 4 decimals: half the file size
            dbg['edge_probs'] = np.round(np.asarray(dbg['edge_probs']), 4).tolist()
            if dbg.get('flag_prob') is not None:
                dbg['flag_prob'] = np.round(np.asarray(dbg['flag_prob']), 4).tolist()
            dbg['nodes_pt'] = np.round(np.asarray(dbg['nodes_pt']), 3).tolist()
            dbg['bboxes_input'] = np.round(np.asarray(dbg['bboxes_input']), 3).tolist()
        keep['extra'] = extra or {}
        with open(path, 'w') as f:
            json.dump(keep, f)

    @staticmethod
    def format_timing(tm):
        """One line text of a timing dict (None -> empty string)."""
        if not tm:
            return ''
        prep = ' '.join('%s %.2f' % (k, tm[k]) for k in
                        ('nodes', 'render', 'cand_edges', 'text_feat', 'edge_feat', 'margin', 'nn_geo')
                        if k in tm)
        return ('N=%d E=%d  total %.2fs = prep %.2f (%s) + inference %.2f + decode %.2f'
                % (tm['n_nodes'], tm['n_edges'], tm['total'], tm['prep'], prep, tm['onnx'], tm['decode']))

    def predict_cells(self, page, table_bbox):
        """predict() and to_cell_infos() in one call.  Returns [] when there is
        nothing to predict."""
        return self.to_cell_infos(self.predict(page, table_bbox))

    # ------------------------------------------------------------------
    # output formats
    # ------------------------------------------------------------------

    @staticmethod
    def _table_view(res, table_idx=None):
        """(cells, n_rows, n_cols) of one table.  table_idx None = the main
        table (the top level of res); k = res['tables'][k]."""
        if table_idx is None or not res.get('tables'):
            return res['cells'], res['n_rows'], res['n_cols']
        t = res['tables'][table_idx]
        return t['cells'], t['n_rows'], t['n_cols']

    @staticmethod
    def n_tables(res):
        """Number of tables found in the box (0 when res is empty)."""
        if not res:
            return 0
        return max(len(res.get('tables') or []), 1 if res.get('cells') else 0)

    @classmethod
    def to_cell_infos(cls, res, table_idx=None):
        """list of table_grid_types.CellInfo, one per table cell, ordered by
        (row, col).  This is what group['table_cells'] holds; the markdown and
        html generators read row, col, row_span, col_span and text.
        table_idx selects one table of res['tables'] (default: the main one)."""
        from .table_grid_types import CellInfo
        if not res or not res['cells']:
            return []
        cells, _, _ = cls._table_view(res, table_idx)
        out = []
        for c in sorted(cells, key=lambda c: (c['row'], c['col'])):
            out.append(CellInfo(
                bbox_idx=int(c['node_ids'][0]),
                row_start=c['row'], row_end=c['row'] + c['row_span'],
                col_start=c['col'], col_end=c['col'] + c['col_span'],
                row=c['row'], col=c['col'], text=c['text'],
                bbox_indices=[int(i) for i in c['node_ids']],
                column_header=c.get('column_header'), row_header=c.get('row_header'),
                row_section=c.get('row_section'), fillable=c.get('fillable'),
                bbox=[float(v) for v in c['bbox']] if c.get('bbox') is not None else None))
        return out

    @classmethod
    def to_grid(cls, res, replicate_span=True, table_idx=None):
        """2-D list of cell texts.  A merged cell writes its text into every
        grid position it covers (the convention of the TEDS evaluation) unless
        replicate_span is False (only the anchor position).  table_idx selects
        one table of res['tables'] (default: the main one)."""
        if not res or not res['cells']:
            return []
        cells, n_rows, n_cols = cls._table_view(res, table_idx)
        grid = [[''] * n_cols for _ in range(n_rows)]
        for c in cells:
            rs, cs = (c['row_span'], c['col_span']) if replicate_span else (1, 1)
            for r in range(c['row'], min(c['row'] + rs, n_rows)):
                for k in range(c['col'], min(c['col'] + cs, n_cols)):
                    grid[r][k] = c['text']
        return grid

    @classmethod
    def to_markdown_tables(cls, res, replicate_span=True):
        """List of markdown strings, one per table of the box, in reading order."""
        return [cls.to_markdown(res, replicate_span, table_idx=k)
                for k in range(cls.n_tables(res))]

    @classmethod
    def to_markdown(cls, res, replicate_span=True, table_idx=None):
        """GFM markdown of the grid (first row is the header row).  Cell text
        has newlines and the pipe character replaced so it cannot break the
        table syntax.  table_idx selects one table (default: the main one)."""
        grid = cls.to_grid(res, replicate_span, table_idx)
        if not grid:
            return ''
        md = ''
        for i, row in enumerate(grid):
            clean = [str(c).replace('\n', ' ').replace('|', '/').strip() for c in row]
            md += '| ' + ' | '.join(clean) + ' |\n'
            if i == 0:
                md += '| ' + ' | '.join(['---'] * len(clean)) + ' |\n'
        return md


def join_reading_order(boxes, texts, line_gap=0.6, *, direction=None):
    """Join node texts in reading order: lines top to bottom (a new line starts
    when the vertical center moves by more than line_gap * median height),
    nodes of a line left to right."""
    if len(texts) == 0:
        return ''
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if direction:
        dx, dy = direction
        axes = np.array([[dx, -dy], [dy, dx]])
        centers = ((b[:, :2] + b[:, 2:]) * 0.5) @ axes
        radii = ((b[:, 2:] - b[:, :2]) * 0.5) @ np.abs(axes)
        b = np.column_stack((centers - radii, centers + radii))
    cy = (b[:, 1] + b[:, 3]) * 0.5
    med_h = float(np.median(b[:, 3] - b[:, 1])) or 1.0
    order = np.argsort(cy, kind='stable')
    lines, cur, last = [], [], None
    for i in order:
        if last is not None and cy[i] - last > line_gap * med_h:
            lines.append(cur)
            cur = []
        cur.append(int(i))
        if len(cur) == 1:
            last = cy[i]                              # the line is anchored at its first node
    if cur:
        lines.append(cur)
    out = []
    for ln in lines:
        ln.sort(key=lambda k: b[k, 0])
        out.append(' '.join(texts[k].strip() for k in ln))
    return ' '.join(out)


def _cell_bounds(b):
    return [
        float(b[:, 0].min()),
        float(b[:, 1].min()),
        float(b[:, 2].max()),
        float(b[:, 3].max()),
    ]
