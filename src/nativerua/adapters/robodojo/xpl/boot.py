"""Register the NativeRUA policy locally and run the official server or client."""
import os
from pathlib import Path
import runpy
import sys


def main():
    role, source = sys.argv[1:3]
    del sys.argv[1:3]
    official = Path(source)
    sys.path[:0] = [str(official), str(official / "XPolicyLab")]
    import XPolicyLab.policy

    XPolicyLab.policy.__path__.insert(0, str(Path(__file__).resolve().parents[5] / "policy"))
    if role == "server":
        runpy.run_path(str(official / "XPolicyLab/setup_policy_server.py"), run_name="__main__")
        return
    if role != "client":
        raise ValueError(f"Unknown XPolicyLab role: {role}")

    import isaaclab.app

    class LeasedAppLauncher(isaaclab.app.AppLauncher):
        def _resolve_device_settings(self, args):
            super()._resolve_device_settings(args)
            args.update(active_gpu=int(os.environ["NATIVERUA_RENDERER_GPU_INDEX"]),
                        physics_gpu=0, multi_gpu=False)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            import carb.settings

            settings = carb.settings.get_settings()
            # The headless app may leave Replicator's RGB overscan settings unset.
            # Four zero coordinates mean the full frame.
            for index in range(4):
                key = f"/rtx/dataWindowNDC/{index}"
                if settings.get(key) is None:
                    settings.set_float(key, 0.0)

    isaaclab.app.AppLauncher = LeasedAppLauncher
    runpy.run_module("src.eval_client.main", run_name="__main__")


if __name__ == "__main__":
    main()
