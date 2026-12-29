"""Collect Layout files for PyMuPDF without importing any product package."""

from hashlib import sha256
from pathlib import Path


PREFIX = "pymupdf/layout/"
RESEARCH_MODULE = "_native/_research.py"
RUNTIME_PARTS = {
    "shared": (
        "_native/__init__.py",
        "_native/bridge.py",
        "_native/cpu_library.py",
        "_native/model_pack.py",
        "_pixels.py",
    ),
    "ocr": ("_native/ocr.py", "_ocr.py", "_ocr_pixels.py"),
    "vigraph": (
        "_layout_graph.py",
        "_table_graph.py",
        "_table_ops.py",
        "_table_pixels.py",
        "common_util.py",
        "fast_ops.py",
        "window_ops.py",
        "_native/local_correction.py",
        "_native/native.py",
    ),
    "integration": (
        "_native/models.py",
        "_native/pipeline.py",
        "_native/runtime.py",
        "runtime.py",
    ),
}
RUNTIME_MODULES = frozenset(path for part in RUNTIME_PARTS.values() for path in part)
PACKS = {
    "default": "1badee626fc1407b23cdf038b31e49311f22976022bf5fcf3d95aecf788e6526",
    "small": "5a81a296bcd5170514c4615b90abee54b3ff7f6aac565a5f0d44796572dd9639",
    "sgc": "6270236686d3d16b702df72ea68e34c37cec83e7a1430a5a687a36b68c69a55a",
}


YAML_HASHES = {
    "vigraph_layout_medium.yaml": "b764f88a5f414e96e5d11ff47485b38b0d70f757470994a49c428af228848e90",
    "vigraph_layout_small.yaml": "e5813172b60355cd92d36f10b4bd85b6f465d8fdea063fa35674d0869ae42b71",
    "vigraph_table_150-64f_multi.yaml": "7ed3b443ffcf4407e882756d7412fae50f03394335914fdbfc81896989ffb747"
}


def check_inference_yaml(resources):
    expected = {PREFIX + "resources/config/" + k: v for k, v in YAML_HASHES.items()}
    actual = {
        name: sha256(data.replace(b"\r\n", b"\n")).hexdigest()
        for name, data in resources.items()
    }
    if actual != expected:
        raise ValueError("Expected only the reviewed ViGraph inference YAML files")


def prepare_packs(layout):
    packs = Path(layout) / "source/layout/resources/mupack"
    if not packs.is_dir() or {p.name for p in packs.iterdir()} != {k + ".mupack" for k in PACKS}:
        raise ValueError("Unexpected MuPack inventory")
    for name, digest in PACKS.items():
        data = (packs / (name + ".mupack")).read_bytes()
        if not data.startswith(b"MUPACK\x01\0") or sha256(data).hexdigest() != digest:
            raise ValueError(f"Unapproved weights for {name}")
    return packs


def distribution_files(layout_root):
    """Return source paths and destinations for the full PyMuPDF wheel."""
    host = Path(layout_root) / "source/layout"
    modules = {
        path.relative_to(host).as_posix(): path for path in host.rglob("*.py")
        if path.name != "_build.py"
    }
    required = RUNTIME_MODULES | {
        "__init__.py", "DocumentLayoutAnalyzer.py", "inference/ViGraph.py",
        "inference/ViGraphTable.py", "inference/HTMLRenderer.py", "inference/ocr.py",
        "table_util.py",
    }
    if not required.issubset(modules):
        raise ValueError(f"Incomplete Layout checkout: {sorted(required - modules.keys())}")
    for path in host.rglob("*"):
        name = path.relative_to(host).as_posix()
        if (path.suffix.lower() in {".onnx", ".vgpack", ".so", ".dll", ".dylib"}
                or (name.startswith("_native/") and path.suffix == ".py" and name not in RUNTIME_MODULES)
                or (path.suffix.lower() == ".mupack" and path.parent != host / "resources/mupack")):
            raise ValueError(f"Unexpected Layout file: {name}")
    resources = {
        PREFIX + path.relative_to(host).as_posix(): path
        for path in host.rglob("*") if path.suffix.lower() in (".yaml", ".yml")
    }
    check_inference_yaml({key: path.read_bytes() for key, path in resources.items()})
    paths = {PREFIX + name: path for name, path in modules.items()}
    paths.update(resources)
    for path in prepare_packs(layout_root).iterdir():
        paths[PREFIX + "_native/" + path.name] = path
    return [(str(path.resolve()), name) for name, path in sorted(paths.items())]
