"""Prepare source data, execute official RoboTwin demonstrations, and export SFT."""
import argparse
from importlib import import_module
import sys


COMMANDS = {
    "manifest": ("catalog", "Verify clean demonstration archives and write the source manifest"),
    "run": ("replay", "Compile and replay one manifest entry through the NativeRUA Harness"),
    "export": ("export", "Export SFT evidence from an existing successful Harness replay"),
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["robotwin"]:
        argv = argv[1:]
    parser = argparse.ArgumentParser(prog="python -m projects.d2c.demo2code.robotwin", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        commands.add_parser(name, help=help_text)
    if not argv or argv[0] in ("-h", "--help"):
        parser.parse_args(argv)
    if argv[0] not in COMMANDS:
        parser.error(f"unknown command: {argv[0]}")
    module, _ = COMMANDS[argv[0]]
    return import_module(f".{module}", __package__).main(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
