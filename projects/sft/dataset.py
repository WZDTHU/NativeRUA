"""Read encoded turns with sliding-window background prefetch, immediate eviction, and length-grouped microbatching."""
from collections import OrderedDict
import concurrent.futures
import hashlib
import json
import random
import threading
from pathlib import Path

import torch


IGNORE = -100


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Turns:
    def __init__(self, cache, max_image_lru=512, prefetch_workers=4):
        self.cache = Path(cache)
        self.summary = json.loads((self.cache / "ready.json").read_text())
        if self.summary["mode"] != "with_reasoning":
            raise ValueError("Expected the all-CoT cache")
        if (self.summary["index_sha256"] != sha256(self.cache / "index.json")
                or self.summary["identity_sha256"] != sha256(self.cache / "identity.json")):
            raise ValueError("Cache index or identity changed")
        self.index = json.loads((self.cache / "index.json").read_text())
        if len(self.index) != self.summary["unique_turns"]:
            raise ValueError("Cache row count changed")

        self._max_image_lru = max_image_lru
        self._image_lru = OrderedDict()
        self._lock = threading.Lock()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=prefetch_workers)
        self._prefetched_futures = {}

    def __len__(self):
        return len(self.index)

    def _load_image(self, sha):
        with self._lock:
            img = self._image_lru.get(sha)
            if img is not None:
                self._image_lru.move_to_end(sha)
                return img
        img = torch.load(self.cache / "images" / (sha + ".pt"), map_location="cpu", weights_only=True)
        with self._lock:
            self._image_lru[sha] = img
            self._image_lru.move_to_end(sha)
            while len(self._image_lru) > self._max_image_lru:
                self._image_lru.popitem(last=False)
        return img

    def _load_turn_raw(self, pos):
        info = self.index[pos]
        turn = torch.load(self.cache / "turns" / f"{pos:06d}.pt", map_location="cpu", weights_only=True)
        if info["id"] != turn["id"] or info["pos"] != pos:
            raise ValueError(f"Cache row mismatch at {pos}")
        tensors = turn["tensors"]
        pixels = [self._load_image(sha) for sha in turn["images"]]
        tensors["pixel_values"] = torch.cat(pixels)
        return tensors

    def prefetch_positions(self, positions):
        """Submit background load tasks for upcoming positions in the sliding window."""
        with self._lock:
            for pos in positions:
                if pos not in self._prefetched_futures:
                    self._prefetched_futures[pos] = self._pool.submit(self._load_turn_raw, pos)

    def __getitem__(self, pos):
        """Fetch turn (from prefetched sliding window if available) and immediately evict it from the turn buffer."""
        fut = None
        with self._lock:
            fut = self._prefetched_futures.pop(pos, None)
        if fut is not None:
            return fut.result()
        return self._load_turn_raw(pos)


def epoch_batches(count, global_batch, seed, epoch, lengths=None, world=8):
    """Build global batches of size `global_batch`.
    When `lengths` is provided, groups turns of nearly identical sequence length into micro-step groups
    of size `world` (8 GPUs), then randomly shuffles those micro-groups into batches of `global_batch`.
    This guarantees every turn is visited once per epoch while all 8 GPUs in any micro-step have matched lengths.
    """
    if count < 1 or global_batch < 1:
        raise ValueError("Dataset and batch must be nonempty")
    rng = random.Random(seed + epoch)
    if lengths is None:
        order = list(range(count))
        rng.shuffle(order)
        return [order[start:start + global_batch] for start in range(0, count, global_batch)]

    if len(lengths) != count:
        raise ValueError("lengths must match dataset count")
    # Tie-break equal lengths randomly with the epoch seed, then sort by token length
    tie_breaker = list(range(count))
    rng.shuffle(tie_breaker)
    sorted_order = sorted(range(count), key=lambda i: (lengths[i], tie_breaker[i]))

    # Keep any remainder (< world) as the tail so every full micro-group has exactly `world` matched-length turns
    rem = count % world
    main_count = count - rem
    micro_groups = [sorted_order[i:i + world] for i in range(0, main_count, world)]
    rng.shuffle(micro_groups)

    flat = [pos for g in micro_groups for pos in g]
    if rem > 0:
        tail = sorted_order[main_count:]
        rng.shuffle(tail)
        flat.extend(tail)
    return [flat[start:start + global_batch] for start in range(0, count, global_batch)]


def local_microbatches(batch, rank, world):
    """Zero-weight padding keeps collectives aligned only for an uneven final batch."""
    steps = (len(batch) + world - 1) // world
    for micro in range(steps):
        position = micro * world + rank
        if position < len(batch):
            yield batch[position], True
        else:
            yield batch[0], False


def shifted_targets(labels):
    targets = labels[0, 1:]
    positions = torch.where(targets != IGNORE)[0]
    if positions.numel() == 0:
        raise ValueError("No supervised next token in this turn")
    return positions, targets[positions]
