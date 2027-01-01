# PyMuPDF Layout

This repository provides the page layout, reading order, table and OCR
integration for the full PyMuPDF package. The separate `pymupdf_layout`
package is an empty compatibility marker that protects upgrades from
PyMuPDF 1.x to 2.x.

To install pymupdf please do `pip install pymupdf`.

Currently the command `pip install pymupdf_layout` will also install pymupdf,
but this is deprecated and will be disabled at some point in the future.

## ViGraph in PyMuPDF

Installing full PyMuPDF automatically installs MuInfer and MuOCR.
ViGraph 0.2.4 runs on MuInfer. Use `Page.get_layout()` for layout
analysis. With Layout enabled, PyMuPDF4LLM uses MuOCR on pages that
need recognition. The 0.2.3 layout model remains available via
`PYMUPDF_LAYOUT_VERSION=0.2.3` for compatibility and lacks this reader.

## Building from source

See the [build and verification guide](REVIEW.md) for Aptest commands
using Git checkouts or prebuilt inference wheels.

The PyMuPDF build combines this checkout with PyMuPDF4LLM. Layout owns
its Python adapters, three ViGraph MuPack files under
`source/layout/resources/mupack` and three inference YAML files under
`source/layout/resources/config`.
MuInfer supplies the native library and Python loader. MuOCR supplies
the reader, detector and recognizer. Both ViGraph versions use MuInfer.
The full wheel declares both dependencies. Make matching wheels available
to pip when installing it. Building the PyMuPDF wheel itself requires
neither dependency's source tree, Rust, ONNX Runtime nor OpenCV.

Run `python -m pytest tests/test_model_resources.py tests/test_distribution.py`
to check the checkout. Run all tests against an installed full build.
Run `python tests/check_wheel_set.py --help` for the full, Lite, standalone
and upgrade checks.

## Invisible text in layout analysis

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
