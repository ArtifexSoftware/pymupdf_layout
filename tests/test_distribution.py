"""Check the installed Layout package and wheel comparisons."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


class Distribution(unittest.TestCase):
    def test_packaged_adapters(self):
        import pymupdf.layout

        root = Path(pymupdf.layout.__file__).parent
        for name in ("__init__.py", "runtime.py", "inference/ViGraph.py", "_native/bridge.py"):
            self.assertTrue((root / name).is_file(), name)
        for excluded in ("_native/_research.py", "_native/cpu_library.py",
                         "_native/local_correction.py", "_native/ocr.py",
                         "_native/pack_writer.py", "_ocr.py", "_ocr_pixels.py"):
            self.assertFalse((root / excluded).exists(), excluded)

    def test_installed_models(self):
        import pymupdf.layout
        from test_model_resources import check_resources

        check_resources(Path(pymupdf.layout.__file__).parent / "resources")

    def test_legacy_pack_is_only_valid_as_a_comparison_input(self):
        from zipfile import ZipFile
        from check_wheel_set import model_files

        with TemporaryDirectory() as tmp:
            old, new = (Path(tmp) / name for name in ("old.whl", "new.whl"))
            with ZipFile(old, "w") as z:
                z.writestr("default.vgpack", b"VGPACK\x01\0same")
            with ZipFile(new, "w") as z:
                z.writestr("default.mupack", b"MUPACK\x01\0same")
            self.assertEqual(model_files([old], baseline=True), model_files([new]))
            with self.assertRaises(AssertionError):
                model_files([old])
            with ZipFile(new, "w") as z:
                z.writestr("default.mupack", b"VGPACK\x01\0same")
            with self.assertRaises(AssertionError):
                model_files([new])

if __name__ == "__main__":
    unittest.main()
