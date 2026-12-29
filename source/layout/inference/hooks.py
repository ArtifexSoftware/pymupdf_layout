"""
hooks.py

Event delegate registry for CNN4GNN (ASCII comments only).

    model.hook('post_model', fn, priority=0, on_error='raise')
    model.unhook('post_model', fn)

A hook is fn(ctx). ctx is one mutable HookContext that lives for one predict()
call. After the hooks of an event ran, the validator of that event checks the
fields the event allows to change; a broken ctx raises HookValidationError
that names the event and the hook that ran last.
"""
import numpy as np

EVENTS = (
    'pre_create_data',
    'post_create_data',
    'pre_model',
    'post_model',
    'pre_postprocess',
    'post_postprocess',
    'post_table',
    'finalize',
)

ON_ERROR = ('raise', 'skip')


class HookValidationError(ValueError):
    """Raised when ctx is inconsistent after the hooks of an event."""


class HookContext:
    """Mutable bag of fields. Unknown attributes read as AttributeError."""

    def __init__(self, event=None, **fields):
        self.event = event
        self.outputs = {}
        self.__dict__.update(fields)

    def get(self, name, default=None):
        return self.__dict__.get(name, default)

    def set_nodes(self, bboxes_pt, texts):
        """Replace the line nodes (boxes in page units and texts).

        Recomputes bboxes_px and bboxes_src, and when the edges were already
        built (pre_model and later) rebuilds edges and stage 2 inputs.
        ctx.data is replaced by a copy; the caller's data_dict is untouched.
        """
        m = self.model
        n_boxes = len(bboxes_pt)
        if n_boxes == 0:
            raise HookValidationError('set_nodes: at least one node is needed')
        self.data = m.set_nodes(self.data, bboxes_pt, texts)
        d = self.data
        self.bboxes_pt, self.bboxes_px = d['bboxes'], d['bboxes_px']
        self.bboxes_src, self.texts = d['bboxes_src'], d['text']
        if 'edge_index' in self.__dict__:
            (self.edge_index, self.union_bboxes, self.text_patterns,
             self.margin_features, self.nn_geo_features) = m._build_stage2_inputs(
                self.bboxes_px, self.texts, self.bboxes_src)

    def rebuild_groups(self):
        """Recompute ctx.groups from node_labels, node_scores, edge_labels."""
        self.groups = self.model._group_nodes(
            self.node_labels, self.node_scores, self.edge_index,
            self.edge_labels, self.bboxes_pt)
        return self.groups

    def __repr__(self):
        return f'HookContext(event={self.event!r}, fields={sorted(self.__dict__)})'


class _Entry:
    __slots__ = ('fn', 'priority', 'on_error', 'name', 'seq')

    def __init__(self, fn, priority, on_error, name, seq):
        self.fn = fn
        self.priority = priority
        self.on_error = on_error
        self.name = name
        self.seq = seq


class HookRegistry:
    def __init__(self):
        self._entries = {e: [] for e in EVENTS}
        self._seq = 0

    def add(self, event, fn, priority=0, on_error='raise', name=None):
        if event not in self._entries:
            raise ValueError(f'unknown hook event {event!r}; known: {EVENTS}')
        if not callable(fn):
            raise TypeError('hook function must be callable')
        if on_error not in ON_ERROR:
            raise ValueError(f'on_error must be one of {ON_ERROR}')
        self._seq += 1
        entry = _Entry(fn, priority, on_error,
                       name or getattr(fn, '__name__', repr(fn)), self._seq)
        lst = self._entries[event]
        lst.append(entry)
        # lower priority first, registration order breaks ties
        lst.sort(key=lambda x: (x.priority, x.seq))
        return fn

    def remove(self, event, fn):
        if event not in self._entries:
            raise ValueError(f'unknown hook event {event!r}')
        before = len(self._entries[event])
        self._entries[event] = [x for x in self._entries[event] if x.fn is not fn]
        return before - len(self._entries[event])

    def has(self, event):
        return bool(self._entries[event])

    def names(self, event):
        return [x.name for x in self._entries[event]]

    def emit(self, event, ctx, extra=()):
        """Run the hooks of event on ctx, then validate. Cheap when empty.

        extra: iterable of (fn, priority, name) that run for this call only,
        merged with the registered hooks by priority.
        """
        entries = self._entries[event]
        if extra:
            tmp = [_Entry(fn, pr, 'raise', nm, 10 ** 9 + k)
                   for k, (fn, pr, nm) in enumerate(extra)]
            entries = sorted(list(entries) + tmp,
                             key=lambda x: (x.priority, x.seq))
        if not entries:
            return ctx
        ctx.event = event
        last = None
        for e in list(entries):
            last = e.name
            try:
                e.fn(ctx)
            except HookValidationError:
                raise
            except Exception:
                if e.on_error == 'skip':
                    continue
                raise
        validator = VALIDATORS.get(event)
        if validator is not None:
            try:
                validator(ctx)
            except HookValidationError as exc:
                raise HookValidationError(
                    f'[hook:{event}] after hook {last!r}: {exc}') from None
        return ctx


# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------

def _need(cond, msg):
    if not cond:
        raise HookValidationError(msg)


def _float_matrix(name, a, rows, cols=None):
    _need(isinstance(a, np.ndarray), f'{name} must be a numpy array')
    _need(a.ndim == 2, f'{name} must be 2-D, got shape {a.shape}')
    _need(a.shape[0] == rows, f'{name} must have {rows} rows, got {a.shape[0]}')
    if cols is not None:
        _need(a.shape[1] == cols, f'{name} must have {cols} cols, got {a.shape[1]}')
    _need(np.issubdtype(a.dtype, np.floating), f'{name} must be float, got {a.dtype}')
    _need(bool(np.isfinite(a).all()), f'{name} has NaN or Inf')


def validate_pre_model(ctx):
    n = len(ctx.bboxes_px)
    _need(n > 0, 'no nodes')
    _need(len(ctx.bboxes_pt) == n, 'bboxes_pt and bboxes_px differ in length')
    _need(len(ctx.texts) == n, f'texts has {len(ctx.texts)} items, nodes {n}')
    _need(ctx.edge_index.ndim == 2 and ctx.edge_index.shape[0] == 2,
          f'edge_index must be (2, E), got {ctx.edge_index.shape}')
    if ctx.edge_index.size:
        _need(int(ctx.edge_index.min()) >= 0 and int(ctx.edge_index.max()) < n,
              'edge_index refers to a node outside 0..N-1')


def validate_post_model(ctx):
    n = len(ctx.bboxes_px)
    e = ctx.edge_index.shape[1]
    _float_matrix('node_logits', ctx.node_logits, n)
    if ctx.edge_logits.size or e:
        _float_matrix('edge_logits', ctx.edge_logits, e)


def validate_pre_postprocess(ctx):
    validate_post_model(ctx)
    _need(0.0 <= float(ctx.edge_threshold) <= 1.0,
          f'edge_threshold must be in 0..1, got {ctx.edge_threshold}')


def validate_post_postprocess(ctx):
    n = len(ctx.bboxes_pt)
    _need(len(ctx.node_labels) == n, 'node_labels length differs from node count')
    _need(len(ctx.node_scores) == n, 'node_scores length differs from node count')
    seen = []
    for g in ctx.groups:
        for k in ('indicies', 'group_bbox', 'class_name'):
            _need(k in g, f'group lacks key {k!r}')
        seen.extend(int(i) for i in g['indicies'])
    _need(len(seen) == len(set(seen)), 'a node belongs to more than one group')
    _need(all(0 <= i < n for i in seen), 'group refers to a node outside 0..N-1')


def validate_post_table(ctx):
    for g in ctx.groups:
        for k in ('group_bbox', 'class_name'):
            _need(k in g, f'group lacks key {k!r}')


def validate_pre_create_data(ctx):
    _need(ctx.use_ocr in (None, 'auto', 'always', True, False),
          f'use_ocr must be None, auto or always, got {ctx.use_ocr!r}')
    _need(ctx.ocr_func is None or callable(ctx.ocr_func),
          'ocr_func must be callable or None')
    _need(isinstance(ctx.ocr_need_iou_threshold, (int, float)),
          'ocr_need_iou_threshold must be a number')


def validate_post_create_data(ctx):
    d = ctx.data
    for k in ('bboxes', 'text', 'bboxes_px', 'bboxes_src', 'image',
              'model_image', 'page_size', 'stage1', 'from_ocr'):
        _need(k in d, f'data lacks key {k!r}')
    n = len(d['text'])
    for k in ('bboxes', 'bboxes_px'):
        a = d[k]
        _need(isinstance(a, np.ndarray) and a.shape == (n, 4),
              f'data[{k!r}] must be an array of shape ({n}, 4)')
    if d['bboxes_src'] is not None:
        _need(np.asarray(d['bboxes_src']).shape == (n, 4),
              f'data["bboxes_src"] must have shape ({n}, 4) or be None')
    if d.get('spans') is not None:
        _need(len(d['spans']) == n, 'data["spans"] must have one entry per node')


def validate_finalize(ctx):
    _need(isinstance(ctx.outputs, dict), 'ctx.outputs must be a dict')
    for k, v in ctx.outputs.items():
        _need(isinstance(k, str), f'outputs key {k!r} must be a string')


VALIDATORS = {
    'finalize':         validate_finalize,
    'pre_create_data':  validate_pre_create_data,
    'post_create_data': validate_post_create_data,
    'pre_model':        validate_pre_model,
    'post_model':       validate_post_model,
    'pre_postprocess':  validate_pre_postprocess,
    'post_postprocess': validate_post_postprocess,
    'post_table':       validate_post_table,
}
