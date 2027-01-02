"""Exercise real-time setup and terminal waits without starting Isaac Sim."""
import hashlib
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from nativerua.adapters.robodojo.backend import Backend
from nativerua.adapters.robodojo.session import NativeDojoBridge, NativeRoboDojoSession


class RealtimeTests(unittest.TestCase):
    def test_realtime_alone_requires_recorder(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            layout = Path(tmp) / "layout.json"
            layout.write_bytes(b"{}")
            spec = {"task": "make_kong", "backend": {"rua_realtime": True},
                    "init": {"layout_path": str(layout), "sha256": hashlib.sha256(b"{}").hexdigest()}}
            with patch.object(Backend, "_boot"):
                backend = Backend(spec, tmp)
            backend.robots, backend.dt = {}, 0.04
            backend.describe = lambda: {}
            backend.env = Mock(sim=None, take_action_cnt=[0], end_flag=[False],
                               unstable_envs=set(), interact=False)
            backend.env.get_env_seed.return_value = 0
            backend.env.obs_manager.instruction = ["test"]
            backend.env.scene_manager.layout_manager.saved_layouts = [{}]
            with self.assertRaisesRegex(ValueError, "RUA_RECORDER_PATH"):
                backend.reset()

    def test_episode_ends_during_reply(self):
        session = object.__new__(NativeRoboDojoSession)
        bridge = session.bridge = object.__new__(NativeDojoBridge)
        bridge.state, bridge.finished, bridge.fault = {"terminal": False}, False, None
        wait = {"for": "model", "at": 0, "seconds": 0.12, "steps": 2}
        reply = {"ended": True, "after": {"terminal": True}, "waits": [wait]}
        bridge.native = SimpleNamespace(call=Mock(return_value=reply))
        self.assertEqual(session.spend_realtime_wait(0.12)["waits"], [wait])
        self.assertTrue(session.over)
        self.assertTrue(bridge.state["terminal"])

    def test_unstable_wait_reports_infrastructure_failure(self):
        session = object.__new__(NativeRoboDojoSession)
        reply = {"ended": True, "unstable": True, "after": None}
        session.bridge = SimpleNamespace(native=Mock())
        session.bridge.native.call.return_value = reply
        with self.assertRaisesRegex(RuntimeError, "infrastructure_failure"):
            session.spend_realtime_wait(0.12)
