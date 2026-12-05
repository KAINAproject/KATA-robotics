"""Pinned teaching and wrist observations shared by the sadocomplete skills."""
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

ROOT = Path("/sadocomplete")
SCHEMA = "kata-taught-reference-v1"


def checked(path, expected):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Teaching asset checksum differs: {path.name}")
    return path


@lru_cache(maxsize=2)
def manifest(checksum):
    return json.loads(checked(ROOT / "manifest.json", checksum).read_bytes())


def bundle(config):
    ref = config["reference"]
    info = manifest(ref["bundle_sha256"])
    if any(ref[key] != info[key] for key in ("session", "episode", "fps")):
        raise ValueError("Profile and teaching episode differ")
    return info


@lru_cache(maxsize=4)
def arrays(name, checksum):
    with np.load(checked(ROOT / name, checksum), allow_pickle=False) as archive:
        values = {k: archive[k] for k in archive.files}
    for value in values.values():
        value.setflags(write=False)
    return values


def asset(config, name):
    return arrays(name, bundle(config)["sha256"][name])
