"""Exercise the installed Rust-only host, including forced OCR on 0.2.4."""

import json
from pathlib import Path
import sys


def check():
    def blocked(name):
        name = Path(str(name)).name.lower()
        return name in ("engine.dll", "engine.so") or name.startswith(
            ("libomp", "libgomp", "libiomp", "vcomp")
        )

    def guard(event, args):
        if event == "ctypes.dlopen" and blocked(args[0]):
            raise AssertionError(f"Unexpected native dependency {args[0]}")

    sys.addaudithook(guard)
    import pymupdf
    from pymupdf.layout._native.cpu_library import BUILD
    from pymupdf.layout.runtime import Runtime

    assert not any(blocked(p) for p in BUILD.iterdir())
    result = {}
    for version in ("0.2.3", "0.2.4"):
        with Runtime(4, version=version, backend="c").request() as model:
            assert model.ops.rust and model.ops.threads == 4
            assert model.session_s1.rust.builtin_stage1
            assert model.session_s2.rust.builtin_stage2
            assert model.table_model.session.rust.builtin_table
            assert model.table_model.ops is model.ops
            with pymupdf.open(sys.argv[1]) as doc:
                groups = model.predict(doc[0], return_groups=True, use_ocr=False)
                assert any(g.get("table_cells") for g in groups)
                result[version] = len(groups)
            if version == "0.2.4":
                with pymupdf.open() as src, pymupdf.open() as scan:
                    sheet = src.new_page(width=500, height=200)
                    sheet.insert_text((35, 60), "DOCUMENT NUMBER", fontsize=26)
                    sheet.insert_text((35, 130), "TOTAL 12345", fontsize=26)
                    page = scan.new_page(width=500, height=650)
                    page.insert_image(
                        (0, 240, 500, 440),
                        pixmap=sheet.get_pixmap(matrix=pymupdf.Matrix(2, 2)),
                    )
                    data = model.create_data(page, use_ocr="always")
                    assert data["from_ocr"] and "12345" in " ".join(data["text"])
                    assert all(
                        s.session.rust.builtin_ocr for s in model.ocr_func.sessions()
                    )
                    import muocr
                    assert isinstance(model.ocr_func._reader, muocr.Reader)
                    assert model.ocr_func._reader._lib is model.session_s1.rust.lib
                    model.predict(page, data_dict=data)
                    result["ocr_lines"] = len(data["text"])
    if sys.platform == "win32":
        import psutil

        files = [m.path for m in psutil.Process().memory_maps()]
    elif sys.platform == "darwin":
        import ctypes as ct

        dyld = ct.CDLL(None)
        name = dyld._dyld_get_image_name
        name.restype = ct.c_char_p
        files = [name(i).decode() for i in range(dyld._dyld_image_count())]
    else:
        files = [
            line.split()[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
        ]
    assert not [p for p in files if blocked(p)]
    assert not {"vigraph", "cv2", "onnx", "onnxruntime", "rapidocr"}.intersection(
        sys.modules
    )
    result["libraries"] = sorted(
        {Path(f).name for f in files if "muruntime" in Path(f).name.lower()}
    )
    assert len(result["libraries"]) == 1
    print(json.dumps(result))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("This test requires assertions")
    check()
