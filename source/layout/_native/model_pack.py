"""Data-only model packs. The runtime needs NumPy, not the ONNX compiler."""

import hashlib
import json
from pathlib import Path
import struct

import numpy as np

ROLES = ("stage1", "stage2", "table")
OCR_ROLES = ("ocr_det", "ocr_rec")
MAGIC = b"MUPACK\x01\0"
PREFIX = struct.Struct("<8sI32s")
MAX_HEADER = 64 * 1024

# Published packs predate the ViGraph name. Normalize their metadata only
# after validating the original header, contract ABI and weights.
_LEGACY_NAME = "cnn4gnn"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


# Reviewed YAML projections for the original medium, small and table packs.
# Map exact files only. Reusing the pack IDs preserves the Rust plan ABI and
# customer correction identities without exposing the training configuration.
_INFERENCE_CONFIGS = {
    "b764f88a5f414e96e5d11ff47485b38b0d70f757470994a49c428af228848e90":
        "5779b0fe8a9386c42a9705dc75a30d407e2cb64743347b163525e84828f882e0",
    "e5813172b60355cd92d36f10b4bd85b6f465d8fdea063fa35674d0869ae42b71":
        "d1dcbc88d7796b63fabe46211fa8cbafb0a529fda0f2ff116093bd844235a09e",
    "7ed3b443ffcf4407e882756d7412fae50f03394335914fdbfc81896989ffb747":
        "dfa4d86b07d158a5584ef77570f9fe9ac03056594ec73df4b12d55c41f5277e9",
}


def config_id(raw):
    approved = _INFERENCE_CONFIGS.get(sha(raw.replace(b"\r\n", b"\n")))
    if approved:
        return approved
    # The 0.2.1 table config additionally records three training-only settings.
    # Leave every inference setting including class order in the contract.
    ignored = (
        "    data_synth_prob:",
        "    data_synth_max_rows:",
        "    data_synth_max_cols:",
    )
    return sha(
        "\n".join(
            line for line in raw.decode().splitlines() if not line.startswith(ignored)
        ).encode()
    )


class ModelPack:
    """Own one immutable FP32 buffer. Each native context retains its pack."""

    def __init__(self, path, abi, expected_sha256=None):
        with Path(path).open("rb") as f:
            prefix = f.read(PREFIX.size)
            if len(prefix) != PREFIX.size:
                raise ValueError("Truncated model pack")
            magic, length, check = PREFIX.unpack(prefix)
            if magic != MAGIC or not 0 < length <= MAX_HEADER:
                raise ValueError("Unknown pack format or invalid header length")
            header = f.read(length)
            if hashlib.sha256(header).digest() != check:
                raise ValueError("Invalid model manifest checksum")
            manifest = json.loads(header)
            if (
                not isinstance(manifest, dict)
                or sha(encode(manifest.get("contract"))) != abi
            ):
                raise ValueError(
                    "Model structure or execution plan differs from engine"
                )
            contract = manifest["contract"]
            size = contract["bytes"]
            data = f.read(size + 1)
        if len(data) != size or sha(data) != manifest.get("weights"):
            raise ValueError("Invalid packed weights")
        digest = hashlib.sha256(prefix + header)
        digest.update(data)
        self.sha256 = digest.hexdigest()
        if expected_sha256 is not None and self.sha256 != expected_sha256:
            raise ValueError("Unexpected model pack SHA-256")
        self._weights = np.frombuffer(data, dtype="<f4")
        if not np.isfinite(self._weights).all():
            raise ValueError("Non-finite weights")
        sources = manifest["sources"]
        self.version = manifest["version"]
        self.abi = abi
        if (
            not isinstance(self.version, str)
            or not self.version.strip()
            or not isinstance(sources, list)
            or len(sources) != len(contract["models"])
            or len(sources) not in (1, len(ROLES))
            or not all(
                isinstance(s, dict)
                and isinstance(s.get("name"), str)
                and s["name"].startswith(
                    spec["role"] + "_" if spec.get("role") in OCR_ROLES
                    else ("vigraph_", _LEGACY_NAME + "_")
                )
                and Path(s["name"]).stem == s["name"]
                and isinstance(s.get("sha256"), str)
                and len(s["sha256"]) == 64
                for s, spec in zip(sources, contract["models"], strict=True)
            )
            or len({s["name"] for s in sources}) != len(sources)
        ):
            raise ValueError("Invalid model identities")
        self._manifest = header

    @property
    def manifest(self):
        # A caller editing descriptors must not change the shapes passed into C.
        return json.loads(self._manifest)

    @property
    def specs(self):
        """Index sessions by role, independent of the original export names."""
        manifest = self.manifest
        specs = {}
        models = manifest["contract"]["models"]
        for i, (source, spec) in enumerate(zip(manifest["sources"], models, strict=True)):
            # The original three-model pack and single Stage 1 pack use position.
            role = spec.get("role", ROLES[i])
            metadata = spec.get("metadata", {})
            for key in tuple(metadata):
                if key.startswith(_LEGACY_NAME + "."):
                    metadata["vigraph." + key.removeprefix(_LEGACY_NAME + ".")] = metadata.pop(key)
            specs[role] = dict(
                id=(ROLES + OCR_ROLES).index(role), sha256=source["sha256"], **spec
            )
        return specs
