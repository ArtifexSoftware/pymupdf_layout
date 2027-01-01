"""Check the public model inventory independently of the native build."""

from hashlib import sha256
from pathlib import Path


RESOURCES = Path(__file__).resolve().parents[1] / "source/layout/resources"
APPROVED = {
    "config/vigraph_layout_medium.yaml": "b764f88a5f414e96e5d11ff47485b38b0d70f757470994a49c428af228848e90",
    "config/vigraph_layout_small.yaml": "e5813172b60355cd92d36f10b4bd85b6f465d8fdea063fa35674d0869ae42b71",
    "config/vigraph_table_150-64f_multi.yaml": "7ed3b443ffcf4407e882756d7412fae50f03394335914fdbfc81896989ffb747",
    "mupack/default.mupack": "1badee626fc1407b23cdf038b31e49311f22976022bf5fcf3d95aecf788e6526",
    "mupack/sgc.mupack": "6270236686d3d16b702df72ea68e34c37cec83e7a1430a5a687a36b68c69a55a",
    "mupack/small.mupack": "5a81a296bcd5170514c4615b90abee54b3ff7f6aac565a5f0d44796572dd9639"
}


def test_model_resources():
    check_resources(RESOURCES)


def check_resources(root):
    paths = {p.relative_to(root).as_posix(): p
             for p in root.rglob("*") if p.is_file()}
    assert set(paths) == set(APPROVED)
    for name, path in paths.items():
        data = path.read_bytes()
        if path.suffix == ".yaml":
            data = data.replace(b"\r\n", b"\n")
        else:
            assert path.suffix == ".mupack" and data.startswith(b"MUPACK\x01\0"), name
        assert sha256(data).hexdigest() == APPROVED[name], name
