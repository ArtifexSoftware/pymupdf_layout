"""
outputs.py

Final result handlers for the 'finalize' event (ASCII comments only).

A handler is fn(ctx) that writes ctx.outputs[key]. Built in:

    html_handler(...)  -> ctx.outputs['html']  (HTMLRenderer)
    xml_handler(...)   -> ctx.outputs['xml']   (sample page / group / line / table schema)

Both skip when their key is already in ctx.outputs, so a user hook that runs
earlier (lower priority number) replaces the default result. Handlers read
ctx.groups, ctx.texts and ctx.bboxes_pt; groups are read only in finalize.
"""
import re
import xml.etree.ElementTree as ET

from .HTMLRenderer import HTMLRenderer

# the built in default handler runs after user hooks of priority 0
DEFAULT_PRIORITY = 1000

_BAD_XML = re.compile('[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]')


def html_handler(title='Document', skip_header_footer=False,
                 full_document=False, merge_spans=True,
                 absorb_header_holes=True, block_attrs=None):
    """Return a finalize handler that writes ctx.outputs['html']."""

    def handler(ctx):
        if 'html' in ctx.outputs:
            return
        renderer = HTMLRenderer(title=title,
                                skip_header_footer=skip_header_footer,
                                merge_spans=merge_spans,
                                absorb_header_holes=absorb_header_holes,
                                style_tables=getattr(getattr(ctx, "model", None), "style_tables", True))
        kw = {}
        if block_attrs is not None:
            kw['block_attrs'] = block_attrs
        spans = ctx.data.get('spans') if getattr(ctx, 'data', None) else None
        if spans is not None:
            kw['spans'] = spans
        fragment = renderer.fragment(ctx.groups, ctx.texts, ctx.bboxes_pt, **kw)
        ctx.outputs['html'] = (renderer.document([fragment])
                               if full_document else fragment)

    handler.__name__ = 'default_html'
    return handler


def _clean(text):
    return _BAD_XML.sub('', text)


def _bbox_attr(box):
    return ','.join(f'{float(v):.2f}' for v in box[:4])


def xml_handler(skip_header_footer=False, pretty=True):
    """Return a finalize handler that writes ctx.outputs['xml'].

    Schema (sample): <page width height><group index class bbox>
    <line bbox>text</line>...</group></page>. A table group with table_cells
    holds <table rows cols><cell row col rowspan colspan header>text</cell>
    </table> instead of lines.
    """

    def handler(ctx):
        if 'xml' in ctx.outputs:
            return
        w, h = ctx.data['page_size']
        root = ET.Element('page', width=f'{w:.2f}', height=f'{h:.2f}')
        for gi, g in enumerate(ctx.groups):
            cls = g.get('class_name', 'text')
            if skip_header_footer and cls in ('page-header', 'page-footer'):
                continue
            ge = ET.SubElement(root, 'group', index=str(gi), **{
                'class': cls, 'bbox': _bbox_attr(g['group_bbox'])})
            cells = g.get('table_cells') or []
            if cls == 'table' and cells:
                n_rows = max(c.row_end for c in cells)
                n_cols = max(c.col_end for c in cells)
                te = ET.SubElement(ge, 'table', rows=str(n_rows),
                                   cols=str(n_cols))
                for c in cells:
                    ce = ET.SubElement(
                        te, 'cell', row=str(c.row_start), col=str(c.col_start),
                        rowspan=str(c.row_span), colspan=str(c.col_span),
                        header=('true' if c.column_header else 'false'))
                    ce.text = _clean(c.text.strip())
                continue
            idx = [i for i in g.get('indicies', [])
                   if 0 <= i < len(ctx.texts) and ctx.texts[i].strip()]
            idx.sort(key=lambda i: (ctx.bboxes_pt[i][1] // 5,
                                    ctx.bboxes_pt[i][0]))
            for i in idx:
                le = ET.SubElement(ge, 'line',
                                   bbox=_bbox_attr(ctx.bboxes_pt[i]))
                le.text = _clean(ctx.texts[i].strip())
        if pretty:
            ET.indent(root)
        ctx.outputs['xml'] = ET.tostring(root, encoding='unicode')

    handler.__name__ = 'default_xml'
    return handler
