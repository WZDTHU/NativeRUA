"""Build a local tensor cache from the complete with_reasoning LIBERO export."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from projects.d2c.demo2code.qwen import configure_processor_pixels, encode


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, indent=2, ensure_ascii=False, allow_nan=False)
        tmp.write("\n")
    os.replace(tmp.name, path)


def source_index(dataset, episodes):
    records = []
    seen = set()
    with dataset.open("rb") as data, episodes.open() as index:
        for line in index:
            ep = json.loads(line)
            eid = ep["episode_id"]
            if eid in seen or ep["first_line"] != len(records) + 1 or ep["turns"] < 1:
                raise ValueError(f"Invalid episode index at {eid}")
            seen.add(eid)
            for turn in range(1, ep["turns"] + 1):
                offset = data.tell()
                row = json.loads(data.readline())
                if row["episode_id"] != eid or row["id"] != f"{eid}/turn-{turn}":
                    raise ValueError(f"Episode order mismatch at {eid} turn {turn}")
                if row["with_reasoning"] is not True or row["target_format"] != "python_tool_call/v1":
                    raise ValueError(f"{row['id']} requires the with_reasoning tool-call export")
                records.append((len(records), offset, row["id"]))
        if data.read(1) or not records:
            raise ValueError("The index must cover every input row exactly once")
    return records, len(seen)


def publish_tensor(path, value):
    """Two workers may encounter the same image. Publish one complete tensor."""
    import torch
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".part-", delete=False)
    try:
        with tmp:
            torch.save(value, tmp)
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            pass
    finally:
        os.unlink(tmp.name)


class Encoder:
    def __init__(self, dataset, model, cache, max_length):
        import torch
        from transformers import AutoProcessor
        torch.set_num_threads(1)
        self.source = dataset.open("rb")
        self.base = dataset.parent
        self.cache = cache
        self.max_length = max_length
        self.processor = AutoProcessor.from_pretrained(model, local_files_only=True)
        configure_processor_pixels(self.processor)

    def __call__(self, item):
        pos, offset, key = item
        self.source.seek(offset)
        row = json.loads(self.source.readline())
        if row["id"] != key:
            raise ValueError(f"Indexed turn changed at {key}")
        for message in row["prompt"] + row["completion"]:
            for call in message.get("tool_calls", []):
                function = call["function"]
                if isinstance(function["arguments"], str):
                    function["arguments"] = json.loads(function["arguments"])
        target, = row["completion"]
        call, = target["tool_calls"]
        code = call["function"]["arguments"]["code"]
        if (call["function"]["name"] != "python" or not target.get("reasoning_content", "").strip()
                or hashlib.sha256(code.encode()).hexdigest() != row["code_sha256"]):
            raise ValueError(f"Missing reasoning or changed Python at {key}")
        tensors, report = encode(row, self.base, self.processor, self.max_length)
        refs = [part["sha256"] for m in row["prompt"] if isinstance(m.get("content"), list)
                for part in m["content"] if part.get("type") == "image"]
        data = dict(tensors)
        pixels = data.pop("pixel_values")
        split_sizes = [int(grid.prod()) for grid in data["image_grid_thw"]]
        for sha, image in zip(refs, pixels.split(split_sizes), strict=True):
            dst = self.cache / "images" / (sha + ".pt")
            if not dst.exists():
                publish_tensor(dst, image.contiguous().clone())
        dst = self.cache / "turns" / f"{pos:06d}.pt"
        if not dst.exists():
            publish_tensor(dst, dict(tensors=data, images=refs, id=key))
        return dict(pos=pos, id=key, tokens=report["tokens"], supervised_tokens=report["supervised_tokens"])


def init_worker(*args):
    global worker
    worker = Encoder(*args)


def encode_item(item):
    return worker(item)


def cache_identity(dataset, episodes, model, max_length):
    import torch
    import transformers
    tokenizer_files = {p.name: sha256(p) for p in model.iterdir()
                       if p.is_file() and (p.suffix in {".jinja", ".model"}
                       or p.name in {"tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
                                     "processor_config.json", "special_tokens_map.json", "config.json"})}
    return dict(dataset_sha256=sha256(dataset), episodes_sha256=sha256(episodes), mode="with_reasoning",
                tokenizer_files=tokenizer_files, max_length=max_length, transformers=transformers.__version__,
                torch=str(torch.__version__), encode_sha256=sha256(ROOT / "projects/d2c/demo2code/qwen.py"),
                prepare_sha256=sha256(Path(__file__)))


def prepare(dataset, episodes, model, cache, workers, max_length):
    if workers < 1:
        raise ValueError("workers must be positive")
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ident = cache_identity(dataset, episodes, model, max_length)
        meta_path = cache / "identity.json"
        if meta_path.exists() and json.loads(meta_path.read_text()) != ident:
            raise ValueError("Inputs or encoder changed. Provide a new cache directory.")
        write_json(meta_path, ident)
        ready = cache / "ready.json"
        if ready.exists():
            return json.loads(ready.read_text())
        items, n_episodes = source_index(dataset, episodes)
        for part in ("images", "turns"):
            (cache / part).mkdir(exist_ok=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=init_worker,
                initargs=(dataset, model, cache, max_length)) as pool:
            index = []
            for entry in pool.map(encode_item, items, chunksize=8):
                index.append(entry)
                if len(index) % 500 == 0:
                    print(f"Encoded {len(index)} / {len(items)} turns", flush=True)
        write_json(cache / "index.json", index)
        summary = dict(mode="with_reasoning", demonstrations=n_episodes, unique_turns=len(index),
                       unique_images=sum(1 for _ in (cache/"images").glob("*.pt")),
                       total_tokens=sum(s["tokens"] for s in index), max_tokens=max(s["tokens"] for s in index),
                       supervised_tokens=sum(s["supervised_tokens"] for s in index), source_sha256=ident["dataset_sha256"],
                       index_sha256=sha256(cache / "index.json"), identity_sha256=sha256(meta_path))
        write_json(ready, summary)
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Path to with_reasoning/all.jsonl")
    parser.add_argument("--episodes", type=Path, required=True, help="Path to episode-index.jsonl from the same export")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=32768)
    args = parser.parse_args()
    print(json.dumps(prepare(**vars(args)), indent=2))
