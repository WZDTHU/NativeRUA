"""Run the archived baseline and expose a recreated scene through the stock RoboTwin socket."""

from __future__ import annotations

import argparse
from contextlib import suppress
from hashlib import sha256
import json
from pathlib import Path
import time
import traceback


CAMERAS = ("head", "left_wrist", "right_wrist")
SERVER_MODULE = "nativerua.adapters.robotwin.server"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    from .native import _json_native

    with path.open("x", encoding="utf-8") as stream:
        json.dump(_json_native(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def load_entry(path):
    from .catalog import load_source

    entry = read_json(path)
    return entry, load_source(entry)


def fresh_sim(entry, episode, output):
    from nativerua.adapters.robotwin import protocol
    from nativerua.adapters.robotwin.sim import TwinSim
    from .native import NativeSession
    from .catalog import instruction_for

    sim = TwinSim()
    sim.task, sim.seed = protocol.check_task(entry["task"]), entry["seed"]
    sim.instruction = instruction_for(episode, sim.task)
    sim.env = NativeSession().open(entry, episode, output, candidate=False)
    try:
        sim.env.step_lim = protocol.step_limit(sim.task)
        sim.env.set_instruction(sim.instruction)
        sim._bind()
        if set(sim.cams) != set(CAMERAS):
            raise RuntimeError("RoboTwin did not bind all three public cameras")
        return sim
    except BaseException:
        sim.close(clear_cache=False)
        raise


def capture(sim, directory, prefix):
    from PIL import Image

    directory.mkdir(exist_ok=True)
    images = sim.observe(CAMERAS, robot_mask=False, depth=False)["images"]
    if set(images) != set(CAMERAS):
        raise RuntimeError("Expected one RGB image from each public camera")
    result = {}
    for camera in CAMERAS:
        rgb = images[camera]
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype.name != "uint8":
            raise ValueError(f"Invalid RoboTwin RGB frame from {camera}")
        path = directory / f"{prefix}-{camera}.png"
        with path.open("xb") as stream:
            Image.fromarray(rgb).save(stream, format="PNG")
        result[camera] = {"path": path.name, "sha256": sha256(path.read_bytes()).hexdigest(),
                          "step": sim.step, "width": rgb.shape[1], "height": rgb.shape[0]}
    return result


def baseline(entry_path, output):
    from .native import SceneMismatch, initial_scene
    from .baseline import collect_baseline

    timings = {}
    sim = None
    phase = "baseline_setup"
    start = time.perf_counter()
    try:
        entry, episode = load_entry(entry_path)
        sim = fresh_sim(entry, episode, output)
        initial = initial_scene(sim.env)
        write_json(output / "initial.json", initial)
        if initial["native_success"]:
            raise SceneMismatch("Archived scene already satisfies the task at initialization")
        before = capture(sim, output / "rgb", "start")
        timings[phase] = time.perf_counter() - start
        phase = "baseline_replay"
        tick = time.perf_counter()
        trace, tcp, success = collect_baseline(sim.env, episode)
        write_json(output / "trace.json", trace)
        write_json(output / "tcp.json", tcp)
        after = capture(sim, output / "rgb", "final")
        timings[phase] = time.perf_counter() - tick
        write_json(output / "grade.json", {
            "task": sim.task, "seed": sim.seed, "source": entry["source"], "success": bool(success),
            "native_grade": bool(sim.env.check_success()), "instruction": sim.instruction,
            "initial_images": before, "terminal_images": after,
            "consumed_plans": trace["consumed_plans"], "timing_s": timings,
        })
    except Exception as error:
        write_failure(output / "failure.json", phase, error)
        raise
    finally:
        if sim is not None:
            sim.close(clear_cache=False)


def write_failure(path, phase, error):
    if not path.exists():
        write_json(path, {"phase": phase, "error": {"type": type(error).__name__, "message": str(error),
                                                  "traceback": traceback.format_exc()}})


def create_session(spec, artifacts):
    """Use the stock RoboTwin session and the pilot's synchronized RGB observation hook."""
    from nativerua.adapters.robotwin.session import create_session as stock_session

    session = stock_session(spec, artifacts)
    session.sim_socket = spec["backend"]["sim_socket"]

    def frames():
        return session.host.pictures(CAMERAS)

    def observation():
        return {"text": f"RoboTwin RGB at simulation step {session.step} (head, left wrist, right wrist).",
                "pictures": list(frames().items())}

    session.frames = frames
    session.canonical_observation = observation
    return session


def serve(entry_path, baseline_dir, output, address):
    from nativerua.adapters._common.daemon import episode as serve_episode, listen
    from nativerua.adapters.robotwin.server import Server
    from .native import SceneMismatch, compare_scenes, initial_scene

    class RestoreServer(Server):
        opened_at = None

        def open(self, task, seed):
            tick = time.perf_counter()
            try:
                if self.sim.env is not None:
                    raise RuntimeError("The demonstration server accepts exactly one open")
                entry, source = load_entry(entry_path)
                if (task, seed) != (entry["task"], entry["seed"]):
                    raise ValueError("Harness task and seed differ from the frozen source")
                self.entry = entry
                self.sim = fresh_sim(entry, source, output)
                scene = initial_scene(self.sim.env)
                match = compare_scenes(read_json(baseline_dir / "initial.json"), scene)
                write_json(output / "candidate-initial.json", scene)
                write_json(output / "initial-comparison.json", match)
                if not match["ok"] or match["initial_native_success"]:
                    raise SceneMismatch(f"Frozen candidate initial state differs from baseline: {match}")
                images = capture(self.sim, output / "native-rgb", "start")
                state = self.sim.proprio()
                self.opened_at = time.perf_counter()
                setup_s = self.opened_at - tick
                write_json(output / "native-start.json", {"task": task, "seed": seed, "source": entry["source"],
                           "images": images, "state": state, "timing_s": {"candidate_setup": setup_s}})
                facts = {"task": task, "seed": seed, "instruction": self.sim.instruction,
                         "instruction_from": "frozen official RoboTwin archive", "step_limit": self.sim.env.step_lim,
                         "setup_s": setup_s, "cameras": list(CAMERAS)}
                return {"facts": facts, "start": state, "seconds": setup_s}
            except Exception as error:
                write_failure(output / "native-failure.json", "candidate_setup", error)
                raise

        def handle(self, op, args):
            if op != "close" or self.opened_at is None or self.sim.env is None:
                return super().handle(op, args)
            tick = time.perf_counter()
            try:
                images = capture(self.sim, output / "native-rgb", "final")
                write_json(output / "native-final.json", {
                    "task": self.sim.task, "seed": self.sim.seed, "source": self.entry["source"],
                    "images": images, "state": self.sim.proprio(), "status": self.sim.status(),
                    "native_grade": bool(self.sim.env.check_success()),
                    "timing_s": {"candidate_replay": tick - self.opened_at,
                                 "terminal_capture": time.perf_counter() - tick},
                })
            except Exception as error:
                write_failure(output / "native-failure.json", "candidate_replay", error)
                raise
            finally:
                super().handle(op, args)
            return {}

    server = RestoreServer()
    server.warm = True  # Use the stock wire hello for a single Harness episode.
    try:
        with listen(str(address)) as listener:
            listener.settimeout(120)
            print(f"Frozen-source socket ready: {address}", flush=True)
            conn, _ = listener.accept()
            with conn:
                print(serve_episode(conn, server, SERVER_MODULE, 1), flush=True)
    finally:
        try:
            if server.sim.env is not None:
                server.sim.close(clear_cache=False)
        finally:
            with suppress(FileNotFoundError):
                address.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    for mode in ("baseline", "server"):
        sub = subparsers.add_parser(mode)
        sub.add_argument("--source-entry", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        if mode == "server":
            sub.add_argument("--baseline", type=Path, required=True)
            sub.add_argument("--socket", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "baseline":
        baseline(args.source_entry, args.output)
    else:
        serve(args.source_entry, args.baseline, args.output, args.socket)


if __name__ == "__main__":
    main()
