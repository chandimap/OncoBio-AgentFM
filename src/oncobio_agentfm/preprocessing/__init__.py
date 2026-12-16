"""Source-bound NSCLC representations for research use."""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, is_dataclass
from datetime import date
from importlib.metadata import version
from pathlib import Path

from torch import Tensor

from oncobio_agentfm.cohort_sources import implementation_fingerprint, require, unique_object
from oncobio_agentfm.research_protocol import load_research_protocol
from oncobio_agentfm.runtime import observed_runtime

ROOT = Path(__file__).resolve().parents[3]
POLICY = ROOT / "configs/preprocessing/nsclc_v1.json"
CONFIG = "8d0b7ff483d6f008e716d8cfcde0b736b9160fdbf92528a0d4b7fdd34cb6e57d"


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _encode(obj: object) -> object:
    if is_dataclass(obj):
        return asdict(obj)
    if type(obj) is date:
        return obj.isoformat()
    if isinstance(obj, Tensor):
        data = obj.detach().cpu().contiguous().numpy()
        affine = getattr(obj, "affine", None)
        return [
            str(data.dtype),
            list(data.shape),
            sha(memoryview(data).cast("B")),
            None if affine is None else affine.tolist(),
        ]
    raise TypeError("unsupported_lineage_value")


def canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_encode
    ).encode()


def digest(value: object) -> str:
    return sha(canonical(value))


def policy(path: Path = POLICY) -> dict:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == CONFIG, "preprocessing_policy_changed")
    return json.loads(raw, object_pairs_hook=unique_object)


def protocol():
    result = load_research_protocol(ROOT / "configs/research/nsclc_os_v1.json")
    require(result.sha256 == policy()["protocol_sha256"], "protocol_changed")
    return result


def implementation() -> str:
    modules = {
        p.name: sha(p.read_bytes().replace(b"\r\n", b"\n"))
        for p in Path(__file__).parent.glob("*.py")
    }
    return digest([implementation_fingerprint(), modules])


def environment() -> dict[str, str]:
    return {
        **observed_runtime(),
        "pydicom": version("pydicom"),
        "os": platform.system(),
        "device": "cpu",
    }
