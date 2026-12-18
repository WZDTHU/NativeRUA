"""Python actor entry point for the managed Tianji supervisor."""

from pathlib import Path
import sys


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("Expected CONFIG OUTPUT MAILBOX")

    # The supervisor replaces PYTHONPATH with its own harness source directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from nativerua.adapters.tianji_robot.real_tianji_operator import run_as_action_operator_runner

    config, output, mailbox = (Path(arg).resolve() for arg in sys.argv[1:])
    raise SystemExit(run_as_action_operator_runner(config, output, mailbox))
