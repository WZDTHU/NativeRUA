"""Freeze and read official RoboTwin demonstration ZIPs without extracting them."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import argparse
import hashlib
import io
import json
import pickle
from pathlib import Path
import re
from typing import TYPE_CHECKING
import zipfile

if TYPE_CHECKING:
    import numpy as np


SCHEMA = "nativerua.robotwin-source-manifest/v1"
VARIANT = re.compile(r"(?P<embodiment>[a-z0-9-]+)_(?P<condition>clean|randomized)_(?P<count>\d+)")
PARTS = {
    "hdf5": ("data", "hdf5"),
    "planner": ("_traj_data", "pkl"),
    "instructions": ("instructions", "json"),
    "video": ("video", "mp4"),
}
READ_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class RoboTwinBatchSource:
    source: dict
    episode: int
    seed: int
    task_config: str
    embodiment: str
    scene_info: dict
    instructions: dict
    left_pose: np.ndarray
    right_pose: np.ndarray
    left_gripper: np.ndarray
    right_gripper: np.ndarray
    joint_action: np.ndarray
    head_rgb: bytes
    head_intrinsic: np.ndarray
    head_cam_to_world: np.ndarray
    head_extrinsic: np.ndarray
    left_plans: tuple[dict, ...]
    right_plans: tuple[dict, ...]

    @property
    def task(self):
        return self.source["task"]

    @property
    def frame_count(self):
        return len(self.joint_action)

    @property
    def left_joint_path(self):
        return tuple(plan["position"] for plan in self.left_plans if plan["status"] == "Success")

    @property
    def right_joint_path(self):
        return tuple(plan["position"] for plan in self.right_plans if plan["status"] == "Success")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _verify_member(bundle, name):
    info = bundle.getinfo(name)
    if not info.file_size:
        raise ValueError(f"Empty archive member {name}")
    sha = hashlib.sha256()
    bytes_read = 0
    with bundle.open(info) as member:
        for chunk in iter(lambda: member.read(READ_CHUNK), b""):
            sha.update(chunk)
            bytes_read += len(chunk)
    if bytes_read != info.file_size:
        raise ValueError(f"Inconsistent uncompressed size for {name}")
    return {"path": name, "size": info.file_size, "crc32": f"{info.CRC:08x}", "sha256": sha.hexdigest()}


def _initial_metadata(scene, task):
    labels = scene.get("info") or {}
    metadata = {}
    if labels.get("{a}") in ("left", "right"):
        metadata["expected_arm"] = labels["{a}"]
    if task == "adjust_bottle" and isinstance(labels.get("{A}"), str):
        metadata["expected_bottle"] = labels["{A}"]
    return metadata


def _scan_archive(path):
    stat = path.stat()
    task = path.parent.name
    archive = {"archive": str(path), "task": task, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    items = []
    rejected = []
    try:
        with zipfile.ZipFile(path) as bundle:
            names = [member.filename for member in bundle.infolist() if not member.is_dir()]
            prefixes = {name.rsplit("/", 1)[0] for name in names if name.endswith("/seed.txt")}
            if len(prefixes) != 1 or len(set(names)) != len(names):
                raise ValueError("Expected a single archive root and unique member names")
            prefix = prefixes.pop()
            variant = VARIANT.fullmatch(prefix.rsplit("/", 1)[-1])
            if variant is None or not re.fullmatch(r"[a-z0-9_]+", task):
                raise ValueError("Unsupported RoboTwin task or archive variant")
            version = variant.group(0)
            embodiment = variant.group("embodiment")
            task_config = "demo_" + variant.group("condition")
            expected = int(variant.group("count"))
            seed_path = f"{prefix}/seed.txt"
            scene_path = f"{prefix}/scene_info.json"
            seed_bytes = bundle.read(seed_path)
            scene_bytes = bundle.read(scene_path)
            seeds = [int(value) for value in seed_bytes.split()]
            scenes = json.loads(scene_bytes)
            if not seeds or any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
                raise ValueError("Missing, negative, or duplicate source seeds")
            archive.update(archive_root=prefix, embodiment=embodiment, task_config=task_config,
                           advertised_episodes=expected, seed_count=len(seeds),
                           seed_sha256=_sha(seed_bytes), scene_file_sha256=_sha(scene_bytes))
            for episode in range(max(expected, len(seeds))):
                try:
                    seed = seeds[episode]
                    scene = scenes[f"episode_{episode}"]
                    members = {
                        kind: _verify_member(bundle, f"{prefix}/{folder}/episode{episode}.{extension}")
                        for kind, (folder, extension) in PARTS.items()
                    }
                    identity = {
                        "dataset": "robotwin", "version": version, "task": task, "episode": f"episode{episode}",
                        "embodiment": embodiment, "task_config": task_config, "seed": seed,
                        "scene_sha256": _sha(_canonical(scene)), **_initial_metadata(scene, task),
                        **{f"{kind}_sha256": member["sha256"] for kind, member in members.items()},
                    }
                    items.append({
                        "id": f"{task}--{task_config}--ep{episode:03d}--s{seed}",
                        "archive": str(path), "archive_root": prefix, "task": task, "task_config": task_config,
                        "embodiment": embodiment, "episode": episode, "seed": seed, "members": members,
                        "source": dict(identity, episode_sha256=_sha(_canonical(identity))),
                    })
                except (KeyError, IndexError, TypeError, ValueError, OSError, RuntimeError, zipfile.BadZipFile) as error:
                    rejected.append({"archive": str(path), "task": task, "episode": episode,
                                     "reason": f"{type(error).__name__}: {error}"})
        after = path.stat()
        if (after.st_size, after.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
            raise ValueError("Archive changed during verification")
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, zipfile.BadZipFile) as error:
        rejected.append({"archive": str(path), "task": task, "reason": f"{type(error).__name__}: {error}"})
        items = []
    archive.update(status="complete" if items and not rejected else "partial" if items else "rejected",
                   verified_episodes=len(items), rejected_records=len(rejected))
    return archive, items, rejected


def freeze_inventory(dataset_root, manifest, *, workers=4, notify=None):
    """Stream every selected member to EOF before writing an exclusive manifest."""
    dataset_root = Path(dataset_root).resolve(strict=True)
    manifest = Path(manifest)
    if manifest.exists():
        raise FileExistsError(manifest)
    started = datetime.now(timezone.utc)
    files = sorted(path for path in dataset_root.rglob("*") if path.is_file())
    archives = [path for path in files if path.suffix.lower() == ".zip"]
    if not archives:
        raise ValueError(f"No ZIP archives under {dataset_root}")
    selected = []
    rejected = [{"archive": str(path), "reason": "not_an_official_zip"} for path in files if path not in archives]
    inventory = []
    ids = set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for archive, items, problems in pool.map(_scan_archive, archives):
            inventory.append(archive)
            rejected.extend(problems)
            for item in items:
                if item["id"] in ids:
                    rejected.append({"id": item["id"], "archive": item["archive"], "task": item["task"],
                                     "episode": item["episode"], "reason": "duplicate_source_id"})
                else:
                    selected.append(item)
                    ids.add(item["id"])
            if notify:
                notify(archive)
    finished = datetime.now(timezone.utc)
    document = {
        "schema": SCHEMA, "dataset_root": str(dataset_root),
        "created_at": started.isoformat(), "completed_at": finished.isoformat(),
        "scan_seconds": (finished - started).total_seconds(),
        "verification": "ZIP member CRC32 and SHA256 streamed to EOF; seed mapping and scene entry required",
        "counts": {
            "archives": len(archives), "archived_bytes": sum(entry["size"] for entry in inventory),
            "tasks": len({item["task"] for item in selected}), "selected_episodes": len(selected),
            "rejected_records": len(rejected),
        },
        "inventory": inventory, "episodes": selected, "rejected": rejected,
    }
    with manifest.open("x", encoding="utf-8") as output:
        json.dump(document, output, ensure_ascii=False)
        output.write("\n")
    return document


def _verified_bytes(bundle, member):
    raw = bundle.read(member["path"])
    if len(raw) != member["size"] or _sha(raw) != member["sha256"]:
        raise ValueError(f"Frozen source differs for {member['path']}")
    return raw


class _TrajectoryUnpickler(pickle.Unpickler):
    """Read the legacy planner arrays using only their NumPy constructors."""

    def find_class(self, module, name):
        import numpy as np

        if module == "numpy" and name in {"ndarray", "dtype"}:
            return getattr(np, name)
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name == "_reconstruct":
            from numpy.core.multiarray import _reconstruct

            return _reconstruct
        raise pickle.UnpicklingError(f"Unsupported trajectory pickle global {module}.{name}")


def _native_plans(segments):
    import numpy as np

    plans = []
    for segment in segments:
        status = segment["status"]
        if not isinstance(status, str) or not status:
            raise ValueError("Missing native planner status")
        if status != "Success":
            # The expert consumes failed planner attempts and can then try an alternate path.
            plans.append(dict(segment))
            continue
        position = np.asarray(segment["position"], dtype=float)
        velocity = np.asarray(segment["velocity"], dtype=float)
        if (position.ndim != 2 or position.shape[1] != 6 or not len(position)
                or velocity.shape != position.shape or not np.isfinite(position).all()
                or not np.isfinite(velocity).all()):
            raise ValueError("Invalid successful ALOHA AgileX planner segment")
        plans.append(dict(segment, position=position, velocity=velocity))
    return tuple(plans)


def load_source(item) -> RoboTwinBatchSource:
    """Load one frozen entry, including both arms' native planner segments."""
    import h5py
    import numpy as np


    source = item["source"]
    identity = {key: value for key, value in source.items() if key != "episode_sha256"}
    if _sha(_canonical(identity)) != source["episode_sha256"]:
        raise ValueError("Frozen source identity digest differs")
    if any(item[key] != source[key] for key in ("seed", "task", "task_config", "embodiment")):
        raise ValueError("Frozen input and source metadata differ")
    episode = item["episode"]
    if source["episode"] != f"episode{episode}" or episode < 0:
        raise ValueError("Frozen episode index differs")
    prefix = item["archive_root"]
    members = item["members"]
    if any(members[kind]["sha256"] != source[f"{kind}_sha256"] for kind in PARTS):
        raise ValueError("Frozen member digests differ from source metadata")
    with zipfile.ZipFile(item["archive"]) as bundle:
        seeds = bundle.read(f"{prefix}/seed.txt").split()
        if int(seeds[episode]) != item["seed"]:
            raise ValueError("Archive seed differs from frozen source")
        scene = json.loads(bundle.read(f"{prefix}/scene_info.json"))[f"episode_{episode}"]
        if _sha(_canonical(scene)) != source["scene_sha256"]:
            raise ValueError("Archive scene metadata differs from frozen source")
        hdf5 = _verified_bytes(bundle, members["hdf5"])
        instructions = json.loads(_verified_bytes(bundle, members["instructions"]))
        planner = _verified_bytes(bundle, members["planner"])

    with h5py.File(io.BytesIO(hdf5), "r") as data:
        joint_action = data["joint_action/vector"][:]
        left_pose = data["endpose/left_endpose"][:]
        right_pose = data["endpose/right_endpose"][:]
        left_gripper = data["endpose/left_gripper"][:]
        right_gripper = data["endpose/right_gripper"][:]
        head = data["observation/head_camera"]
        head_rgb = bytes(head["rgb"][0])
        head_intrinsic = head["intrinsic_cv"][0]
        head_cam_to_world = head["cam2world_gl"][0]
        head_extrinsic = head["extrinsic_cv"][0]

    frames = len(joint_action)
    arrays = ((joint_action, (frames, 14)), (left_pose, (frames, 7)), (right_pose, (frames, 7)),
              (left_gripper, (frames,)), (right_gripper, (frames,)), (head_intrinsic, (3, 3)),
              (head_cam_to_world, (4, 4)), (head_extrinsic, (3, 4)))
    if frames < 2 or any(data.shape != shape or not np.isfinite(data).all() for data, shape in arrays):
        raise ValueError(f"Invalid sampled ALOHA AgileX data for {item['id']}")
    if not head_rgb:
        raise ValueError(f"Missing initial head RGB bytes for {item['id']}")
    trajectory = _TrajectoryUnpickler(io.BytesIO(planner)).load()
    return RoboTwinBatchSource(
        source=source, episode=episode, seed=item["seed"], task_config=item["task_config"],
        embodiment=item["embodiment"], scene_info=scene, instructions=instructions, left_pose=left_pose,
        right_pose=right_pose, left_gripper=left_gripper, right_gripper=right_gripper, joint_action=joint_action,
        head_rgb=head_rgb, head_intrinsic=head_intrinsic, head_cam_to_world=head_cam_to_world,
        head_extrinsic=head_extrinsic, left_plans=_native_plans(trajectory["left_joint_path"]),
        right_plans=_native_plans(trajectory["right_joint_path"]),
    )


def instruction_for(episode, task):
    instructions = episode.instructions
    if isinstance(instructions, dict):
        choices = [text for key in ("seen", "unseen") for text in instructions.get(key, []) if isinstance(text, str)]
    elif isinstance(instructions, list):
        choices = [text for text in instructions if isinstance(text, str)]
    else:
        choices = [instructions] if isinstance(instructions, str) else []
    choices = [text.strip() for text in choices if text.strip()]
    arm = episode.scene_info.get("info", {}).get("{a}")
    if arm in ("left", "right"):
        opposite = "right" if arm == "left" else "left"
        compatible = [text for text in choices if not re.search(r"\b" + opposite + r"\b", text, re.I)]
        choices = compatible or choices
    if not choices:
        raise ValueError(f"No text instruction for {task} in the official demonstration")
    return choices[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root")
    parser.add_argument("manifest")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    result = freeze_inventory(args.dataset_root, args.manifest, workers=args.workers,
                              notify=lambda archive: print(json.dumps(archive), flush=True))
    print(json.dumps(result["counts"]), flush=True)


if __name__ == "__main__":
    main()
