"""CLI entrypoint for RoboDojo Demo2Code data synthesis.

Usage:
  1. Generate verified training layout manifest (strictly excluding test set):
     python -m projects.d2c.demo2code.robodojo train-manifest --out train-manifest.json
  2. Convert RoboDojo HDF5 demos into NativeRUA multi-turn SFT data:
     python -m projects.d2c.demo2code.robodojo demo2code --hdf5-root ... --out ... --episodes-per-task 10
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .derive import convert_batch
from .split_guard import LEROBOT_35_TASKS, ROBODOJO_42_TASKS, build_train_layout_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="RoboDojo Demo2Code Data Synthesis")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_man = sub.add_parser("train-manifest", help="Generate verified training layout manifest")
    p_man.add_argument("--out", required=True)
    p_man.add_argument("--train-group", "--layout-group", dest="train_group", type=int, default=100)
    p_man.add_argument("--layout-start", type=int, default=100)
    p_man.add_argument("--layout-end", type=int, default=249)
    p_man.add_argument("--train-layout-root", default=None)
    p_man.add_argument("--tasks", nargs="*", default=None)

    p_d2c = sub.add_parser("demo2code", help="Convert RoboDojo training demos into NativeRUA SFT data")
    p_d2c.add_argument("--hdf5-root", default="./data/RoboDojo_src")
    p_d2c.add_argument("--out", required=True)
    p_d2c.add_argument("--tasks", nargs="*", default=None)
    p_d2c.add_argument("--episodes-per-task", type=int, default=5)
    p_d2c.add_argument("--start-episode", type=int, default=0)

    args = parser.parse_args()
    if args.cmd == "train-manifest":
        tasks = args.tasks or list(ROBODOJO_42_TASKS)
        kw = dict(tasks=tasks, train_group=args.train_group, layout_ids=range(args.layout_start, args.layout_end + 1))
        if args.train_layout_root:
            kw["train_layout_root"] = args.train_layout_root
        res = build_train_layout_manifest(**kw)
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items() if k not in ("cases", "layout_files", "skipped")}, indent=2))
    elif args.cmd == "demo2code":
        tasks = args.tasks or list(LEROBOT_35_TASKS)
        res = convert_batch(
            hdf5_root=args.hdf5_root,
            output_dir=args.out,
            tasks=tasks,
            episodes_per_task=args.episodes_per_task,
            start_episode=args.start_episode,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
