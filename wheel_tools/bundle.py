"""Collect Layout files for PyMuPDF without importing any product package."""

from hashlib import sha256
from pathlib import Path
import subprocess


PREFIX = "pymupdf/layout/"
RESEARCH_MODULE = "_native/_research.py"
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
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=host)
    packs = prepare_packs(layout_root)
    paths = {}
    resources = {}
    for name in tracked.decode("utf-8").split("\0"):
        if not name:
            continue
        path = host / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or invalid Layout file: {name}")
        if path.parent == packs:
            name = "resources/mupack/" + path.name
        elif path.suffix == ".yaml":
            resources[PREFIX + name] = path.read_bytes()
        elif path.suffix != ".py" or name in (RESEARCH_MODULE, "_native/pack_writer.py", "_build.py"):
            raise ValueError(f"Unexpected Layout file: {name}")
        paths[PREFIX + name] = path
    check_inference_yaml(resources)
    if any(PREFIX + "resources/mupack/" + key + ".mupack" not in paths for key in PACKS):
        raise ValueError("Missing tracked MuPack")
    return [(str(path.resolve()), name) for name, path in sorted(paths.items())]
