"""Bind a trusted, data-only handover ZIP to a specific deployed base pack."""

from dataclasses import dataclass
import io
import json
from pathlib import Path
import re
import tempfile
import zipfile

from .model_pack import sha


@dataclass(frozen=True)
class Correction:
    path: Path
    sha256: str
    base_sha256: str
    features: object  # Reviewed FeatureSet from the host, never code from the ZIP.

    loader: object  # Host implementation of from_zip, with trusted feature definitions.

    def bind(self, model):
        if model.base_sha256 != self.base_sha256:
            raise ValueError("Correction was approved for a different base pack")
        if self.features is None:
            raise ValueError("Supply a trusted FeatureSet")
        features = self.features
        blob = Path(self.path).read_bytes()
        if sha(blob) != self.sha256:
            raise ValueError("Unexpected correction SHA-256")
        with tempfile.TemporaryDirectory() as tmp:
            clean = Path(tmp) / "model.zip"
            with (
                zipfile.ZipFile(io.BytesIO(blob)) as src,
                zipfile.ZipFile(clean, "w") as dst,
            ):
                self._copy_models(src, dst, features)
            wrapper = self.loader(
                model, str(clean), features=features, allow_experiment=False
            )
        for side in ("node", "edge"):
            predictor = getattr(wrapper, side + "_model")
            if predictor is None:
                continue
            gated = wrapper.doc_classifier is not None
            if predictor.n_features_ != len(
                features.names(side)
            ) + predictor.n_classes_ + int(gated):
                raise ValueError(f"Incompatible {side} features")
            if (
                gated
                and getattr(predictor, "gate_col", None) != predictor.n_features_ - 1
            ):
                raise ValueError("Unexpected document category column")
        return wrapper._hook

    @staticmethod
    def _copy_models(src, dst, features):
        # Whitelist data referenced by the manifest. No Python, paths, or rules
        # are forwarded to the host's loader.
        files = set(src.namelist())
        if len(files) != len(src.namelist()):
            raise ValueError("Duplicate correction ZIP member")
        manifest = json.loads(src.read("manifest.json"))
        if manifest.get("experiment") or set(manifest["sides"]) - {"node", "edge"}:
            raise ValueError("Unsupported correction settings")
        embedded = manifest.pop("features", None)
        if embedded and embedded["version"] != features.version:
            raise ValueError("Incompatible PDF feature version")
        keep = {"manifest.json"}
        gated = bool(manifest.get("doctype"))
        if gated:
            if manifest["doctype"]["file"] != "doctype.json":
                raise ValueError("Bad document classifier entry")
            keep.add("doctype.json")
        for side, info in manifest["sides"].items():
            cats = set()
            for entry in info["models"]:
                name, cat = entry["file"], entry["category"]
                if (
                    cat in cats
                    or (gated and (type(cat) is not int or cat <= 0))
                    or (not gated and cat is not None)
                ):
                    raise ValueError("Invalid or duplicate document category")
                cats.add(cat)
                stem = side + (f"_cat{cat}" if gated else "")
                if not re.fullmatch(stem + r"\.(onnx|json)", name):
                    raise ValueError("Invalid correction model member")
                keep.update((name, name + ".meta.json"))
            if not cats:
                raise ValueError("Empty correction side")
        if not keep <= files:
            raise ValueError("Missing correction model data")
        dst.writestr("manifest.json", json.dumps(manifest))
        for name in sorted(keep - {"manifest.json"}):
            dst.writestr(name, src.read(name))
