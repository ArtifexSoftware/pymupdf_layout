"""Check source staging without research tools, models or a network connection."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from wheel_tools import bundle
finally:
    sys.path.pop(0)


class Distribution(unittest.TestCase):
    def test_packaged_adapters(self):
        root = Path(__file__).resolve().parents[1]
        paths = {name for _, name in bundle.distribution_files(root)}
        for name in ("__init__.py", "runtime.py", "inference/ViGraph.py", "_native/bridge.py"):
            self.assertIn(bundle.PREFIX + name, paths)
        for key in bundle.PACKS:
            self.assertIn(bundle.PREFIX + "_native/" + key + ".mupack", paths)
        for excluded in (bundle.RESEARCH_MODULE, "_native/cpu_library.py",
                         "_native/local_correction.py", "_native/ocr.py",
                         "_ocr.py", "_ocr_pixels.py"):
            self.assertNotIn(bundle.PREFIX + excluded, paths)

    def test_missing_or_modified_packs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "inventory"):
                bundle.prepare_packs(root)
            packs = root / "source/layout/resources/mupack"
            packs.mkdir(parents=True)
            for name in bundle.PACKS:
                (packs / (name + ".mupack")).write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Unapproved weights"):
                bundle.prepare_packs(root)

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

    def test_modified_inference_yaml(self):
        with self.assertRaisesRegex(ValueError, "inference YAML"):
            bundle.check_inference_yaml({
                bundle.PREFIX + "resources/config/" + name: b"unreviewed"
                for name in bundle.YAML_HASHES
            })


if __name__ == "__main__":
    unittest.main()
