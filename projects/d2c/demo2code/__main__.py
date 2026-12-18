import argparse
import json
from pathlib import Path
from .dataset import build, read, write


def main():
    parser = argparse.ArgumentParser(description="Episode-first demo-to-code pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("build")
    p.add_argument("manifest")
    p.add_argument("output")
    p = commands.add_parser("replay")
    p.add_argument("manifest")
    p.add_argument("output")
    p = commands.add_parser("compile")
    p.add_argument("plan")
    p.add_argument("output")
    p = commands.add_parser("qwen-check")
    p.add_argument("dataset")
    p.add_argument("processor")
    p.add_argument("output")
    p.add_argument("--max-length", type=int, default=32768)
    p = commands.add_parser("evaluate")
    p.add_argument("manifest")
    p.add_argument("output")
    p.add_argument("--model-config", required=True)
    p.add_argument("--training-manifest")
    p.add_argument("--holdout-layouts", action="store_true")
    p.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if args.command == "build":
        result = build(args.manifest, args.output)
    elif args.command == "replay":
        from .replay import replay
        result = replay(args.manifest, args.output)
    elif args.command == "compile":
        from .compile import compile_plan
        code, result = compile_plan(read(args.plan))
        Path(args.output).write_text(code)
        write(args.output + ".json", result)
    elif args.command == "qwen-check":
        from .qwen import validate
        result = validate(args.dataset, args.processor, args.output, args.max_length)
    else:
        from .evaluate import evaluate
        result = evaluate(
            args.manifest,
            args.output,
            args.model_config,
            args.training_manifest,
            args.execute,
            holdout_layouts=args.holdout_layouts,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command == "build" and not result["episodes"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
