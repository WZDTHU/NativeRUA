"""Pack numeric demonstration data for replay without copying source video frames."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PACK_SCHEMA = "nativerua.libero-demo-source/v1"
NUMERIC_FIELDS = (
    "actions", "states", "obs/ee_pos", "obs/ee_ori", "obs/joint_states",
    "obs/gripper_states",
)


def as_text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def state_sha(state):
    return hashlib.sha256(np.ascontiguousarray(state, dtype="<f8").tobytes()).hexdigest()


def pack_task(source, destination, suite):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(source, "r") as src:
        data = src["data"]
        bddl = Path(as_text(data.attrs["bddl_file_name"])).name
        task = bddl.removesuffix(".bddl")
        demo_keys = sorted((key for key in data if key.startswith("demo_")),
                           key=lambda key: int(key.split("_")[-1]))
        if len(demo_keys) != int(data.attrs["num_demos"]) or not demo_keys:
            raise ValueError(f"Invalid episode count in {source}")
        if destination.exists():
            with h5py.File(destination, "r") as existing:
                if (existing.attrs.get("schema") != PACK_SCHEMA
                        or existing.attrs.get("task") != task
                        or existing.attrs.get("suite") != suite
                        or existing.attrs.get("source_filename") != source.name
                        or len(existing["episodes"]) != len(demo_keys)):
                    raise ValueError(f"Existing pack has a different identity: {destination}")
            return len(demo_keys)
        fd, temp_name = tempfile.mkstemp(prefix=destination.name + ".", dir=destination.parent)
        os.close(fd)
        temp = Path(temp_name)
        try:
            with h5py.File(temp, "w") as out:
                out.attrs.update(schema=PACK_SCHEMA, suite=suite, task=task, bddl=bddl,
                                 source_filename=source.name, source_path=str(source.resolve()))
                for key in ("env_args", "problem_info", "macros_image_convention"):
                    out.attrs[key] = as_text(data.attrs[key])
                models, episodes = out.create_group("models"), out.create_group("episodes")
                for key in demo_keys:
                    demo = data[key]
                    ep = episodes.create_group(key)
                    xml = as_text(demo.attrs["model_file"]).encode()
                    model_sha = hashlib.sha256(xml).hexdigest()
                    if model_sha not in models:
                        models.create_dataset(model_sha, data=np.frombuffer(xml, dtype="u1"),
                                              compression="gzip", compression_opts=3)
                    initial = np.asarray(demo.attrs["init_state"])
                    if not np.array_equal(initial, demo["states"][0]):
                        raise ValueError(f"{source.name}/{key} has conflicting starting states")
                    size = len(demo["actions"])
                    if demo["actions"].shape != (size, 7) or size == 0:
                        raise ValueError(f"Invalid native action shape: {source.name}/{key}")
                    ep.attrs.update(model_sha256=model_sha, initial_state_sha256=state_sha(initial),
                                    frames=size)
                    for field in NUMERIC_FIELDS:
                        arr = demo[field][:]
                        if len(arr) != size or not np.isfinite(arr).all():
                            raise ValueError(f"Invalid {field}: {source.name}/{key}")
                        ep.create_dataset(field.split("/")[-1], data=arr, compression="gzip",
                                          compression_opts=1, shuffle=True)
            # Exclusive publication also handles concurrent packers.
            try:
                os.link(temp, destination)
            except FileExistsError:
                return pack_task(source, destination, suite)
        finally:
            temp.unlink(missing_ok=True)
    return len(demo_keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", choices=SUITES)
    parser.add_argument("--task")
    args = parser.parse_args()
    for suite in (args.suite,) if args.suite else SUITES:
        files = sorted((args.data / suite).glob("*_demo.hdf5"))
        if args.task:
            files = [p for p in files if p.name == args.task + "_demo.hdf5"]
        if not files:
            raise ValueError(f"No requested tasks under {args.data / suite}")
        for file in files:
            path = args.output / suite / file.name
            count = pack_task(file, path, suite)
            print(json.dumps(dict(suite=suite, task=file.stem.removesuffix("_demo"),
                                  demos=count, bytes=path.stat().st_size)), flush=True)


if __name__ == "__main__":
    main()
