This is an empty package that is required by pymupdf-2.x, in order to avoid
a pip bug that can result in a broken installation when upgrading from
pymupdf-1.x to pymupdf-2.x.

[The pymupdf-2.x package now contains the layout code that used to be in
pymupdf_layout-1.x.]

To install pymupdf please do `pip install pymupdf`.

Currently the command `pip install pymupdf_layout` will also install pymupdf,
but this is deprecated and will be disabled at some point in the future.

### Invisible text in layout analysis

The optional `invisible_text` keyword on `Page.get_layout()` controls which PDF
text is supplied to the layout model for that call. For example, a slide may
use images for display and retain its body text in an invisible text layer.

```python
from pymupdf.layout import InvisibleText

page.get_layout(invisible_text=InvisibleText.KEEP)
```

- `KEEP_UNLESS_VISIBLE_TEXT_EXISTS` (default) preserves the existing layout
  heuristic. On mixed pages it can discard invisible text regions.
- `KEEP` retains invisible text as layout input, including on mixed pages.
- `IGNORE` drops transparent or unpainted spans, even on an entirely invisible
  text layer. Visible spans on the same line keep their own bounds.

The corresponding uppercase strings are also accepted. These modes concern
existing PDF text. OCR and Markdown generation are handled by the caller.
