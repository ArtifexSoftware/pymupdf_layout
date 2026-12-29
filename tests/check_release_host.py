"""Exercise the public 4LLM API from an installed ORT, direct C or Rust wheel."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def scan(pdf):
    with pdf.open() as src, pdf.open() as doc:
        sheet = src.new_page(width=500, height=200)
        sheet.insert_text((35, 60), "DOCUMENT NUMBER", fontsize=26)
        sheet.insert_text((35, 130), "TOTAL 12345", fontsize=26)
        page = doc.new_page(width=500, height=650)
        page.insert_image(sheet.rect, pixmap=sheet.get_pixmap(matrix=pdf.Matrix(2, 2)))
        return doc.tobytes()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture", type=Path)
    p.add_argument("engine", choices=("ort", "c", "rust"))
    p.add_argument("version", choices=("0.2.3", "0.2.4"))
    args = p.parse_args()
    import pymupdf
    import pymupdf.layout
    import pymupdf4llm
    from pymupdf.layout import DocumentLayoutAnalyzer as adapter

    runtime = adapter.get_runtime()
    if runtime.version != args.version:
        raise ValueError(f"Unexpected model {runtime.version}")
    native = args.engine != "ort"
    for role in ("stage1", "stage2", "table", "ocr_det", "ocr_rec"):
        if role.startswith("ocr") and args.version == "0.2.3":
            continue
        if runtime.backends[role] != ("c" if native else "ort"):
            raise ValueError(f"Unexpected backend for {role}")
    model = adapter.get_model()
    if native and bool(model.ops.rust) != (args.engine == "rust"):
        raise ValueError("Wrong page implementation")
    if native:
        import muruntime
        BUILD = Path(muruntime.__file__).parent

        expected = "muruntime" if args.engine == "rust" else "engine"
        libraries = [
            f for f in BUILD.iterdir() if f.suffix in (".dll", ".so", ".dylib")
        ]
        if not any(expected in library.name for library in libraries):
            raise ValueError(f"Missing {args.engine} in bundle")

    def unexpected(*args, **kwargs):
        raise AssertionError("4LLM invoked geometric table detection")

    pymupdf.Page.find_tables = unexpected
    outputs = {}
    for mode in ("markdown", "html"):
        options = {"table_output": mode} if mode == "html" else {}
        with pymupdf.open(args.fixture) as doc:
            text = pymupdf4llm.to_markdown(doc, use_ocr=False, pages=[0], **options)
        token = "<table" if mode == "html" else "|"
        if token not in text:
            raise ValueError(f"Missing {mode} table")
        outputs[mode] = hashlib.sha256(text.encode()).hexdigest()

    if args.version == "0.2.4":
        raw = scan(pymupdf)
        from pymupdf4llm.helpers.utils import analyze_page

        with pymupdf.open("pdf", raw) as doc:
            if not analyze_page(doc[0], classify=False)["img_area"]:
                raise ValueError("Missing scan statistics")
        for explicit in (False, True):
            opts = {"ocr_function": pymupdf.layout.ocr_page} if explicit else {}
            with pymupdf.open("pdf", raw) as doc:
                text = pymupdf4llm.to_markdown(doc, **opts)
            recognized = "12345" in text
            outputs["builtin_scan" if explicit else "default_scan"] = recognized
            if not recognized:
                raise ValueError(f"Missing scan text with {explicit=}")
        from pymupdf4llm.ocr import OCRMode

        with pymupdf.open("pdf", raw) as doc:
            text = pymupdf4llm.to_markdown(doc, use_ocr=OCRMode.FORCE_KEEP_OLD)
            if "12345" not in text:
                raise ValueError("Forced OCR did not recognize the scan")
        with pymupdf.open("pdf", raw) as doc:
            if "12345" in pymupdf4llm.to_markdown(doc, use_ocr=False):
                raise ValueError("Disabled OCR ran on the scan")
        calls = []

        def custom(page, **kwargs):
            calls.append(page.number)

        with pymupdf.open("pdf", raw) as doc:
            pymupdf4llm.to_markdown(doc, ocr_function=custom)
        if calls != [0]:
            raise ValueError("Caller-supplied OCR was not selected")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scan.pdf"
            path.write_bytes(raw)
            results = pymupdf4llm.convert_batch([str(path), str(path)], workers=2)
            if len(results) != 2 or not all(
                result.success and "12345" in result.output for result in results
            ):
                raise ValueError(f"Missing OCR text in batch: {results}")
            outputs["batch_scans"] = len(results)

    used = sorted({"vigraph", "cv2", "rapidocr", "onnxruntime"} & sys.modules.keys())
    if native and used:
        raise ValueError(f"Unexpected optional imports: {used}")
    print(
        json.dumps(
            dict(
                engine=args.engine,
                version=runtime.version,
                outputs=outputs,
                imports=used,
            )
        )
    )


if __name__ == "__main__":
    main()
