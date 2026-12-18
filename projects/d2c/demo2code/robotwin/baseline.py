"""Measure public RoboTwin arm frames while replaying official archived plans."""

from contextlib import contextmanager
import threading

from . import archive
from .native import run_baseline


TCP_SCHEMA = "nativerua.robotwin-archive-link6/v2"
_RECORDER_LOCK = threading.RLock()


@contextmanager
def _record_link6(task, native):
    """Add read-only proprioception at the archive recorder's existing boundaries."""
    with _RECORDER_LOCK:
        original = archive._state

        def measure(current):
            state = original(current)
            if current is task:
                state["_link6"] = {arm: {
                    key: value.tolist() if hasattr(value, "tolist") else value
                    for key, value in values.items()
                } for arm, values in native.proprio().items()}
            return state

        archive._state = measure
        try:
            yield
        finally:
            archive._state = original


def _split(state):
    native = {arm: state[arm] for arm in archive.ARMS}
    return native, {"native": native, "proprio": state["_link6"]}


def collect_baseline(task, episode):
    """Return (archive trace, aligned measured link6 evidence, native grade).

    This runs the frozen plans using the existing official replay. The stock
    NativeRUA simulator binding is used solely to read the link6 transforms and
    gripper/joint observations. No private scene state enters the candidate.
    """
    from nativerua.adapters.robotwin.protocol import TABLE_TOP_Z
    from nativerua.adapters.robotwin.sim import TwinSim

    native = TwinSim()
    native.env = task
    native._bind()
    try:
        with _record_link6(task, native):
            trace, success = run_baseline(task, episode)
    finally:
        # The runner owns the task and its native resources.
        native.env = None

    tcp = {"schema": TCP_SCHEMA, "stages": [],
           "table_top_m": TABLE_TOP_Z + float(task.table_z_bias)}
    for key in ("initial", "final"):
        trace[key], tcp[key] = _split(trace[key])
    for stage in trace["stages"]:
        measurement = {}
        for key in ("before", "after"):
            stage[key], measurement[key] = _split(stage[key])
        tcp["stages"].append(measurement)
    return trace, tcp, success
