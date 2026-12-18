"""Read the explicit initial state and physics model for an original LIBERO demo."""
from __future__ import annotations

import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np


def read_start(path, index, suite, bddl_name):
    with h5py.File(path, "r") as source:
        if (source.attrs.get("schema") != "nativerua.libero-demo-source/v1"
                or source.attrs["suite"] != suite or source.attrs["bddl"] != bddl_name):
            raise ValueError("The demonstration pack does not match the requested LIBERO task")
        episode = source[f"episodes/demo_{index}"]
        state = np.asarray(episode["states"][0], dtype="<f8")
        digest = hashlib.sha256(state.tobytes()).hexdigest()
        if digest != episode.attrs["initial_state_sha256"]:
            raise ValueError("Initial state differs from the source receipt")
        model_sha = str(episode.attrs["model_sha256"])
        xml = source["models"][model_sha][:].tobytes()
        if hashlib.sha256(xml).hexdigest() != model_sha:
            raise ValueError("Source model checksum mismatch")
    return state, xml.decode(), model_sha


def resolve_assets(xml, libero_assets):
    """Only relocate asset files. Preserve all geometry, joints, fixtures and cameras."""
    import robosuite

    model = ET.fromstring(xml)
    robosuite_assets = Path(robosuite.__file__).resolve().parent / "models/assets"
    for elem in model.findall(".//asset/*[@file]"):
        old = Path(elem.attrib["file"])
        if old.is_file():
            continue
        indices = [i for i, part in enumerate(old.parts) if part == "assets"]
        if not indices:
            raise FileNotFoundError(old)
        i = indices[-1]
        relative = Path(*old.parts[i + 1:])
        is_robosuite = "robosuite" in old.parts[:i] and old.parts[i - 1] == "models"
        base = robosuite_assets if is_robosuite else Path(libero_assets)
        candidate = base / relative
        if not candidate.is_file():
            raise FileNotFoundError(f"Missing model asset {old} mapped to {candidate}")
        elem.set("file", str(candidate))
    return ET.tostring(model, encoding="unicode")
