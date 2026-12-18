#!/usr/bin/env python3
"""Multi-node HSDP Multimodal Continual Pretraining (CPT) & SFT trainer.

Combines train_cpt_9b.py's streaming online length-paired index loader with
memory-efficient HSDP engineering (SelectiveActivationOffload,
optional Adam moment CPU offload, BF16 rank-0 load, and 18-shard HF export).
"""
import argparse
import copy
import ctypes
import gc
import json
import math
import os
import random
import shutil
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_state_dict,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
from transformers.optimization import get_cosine_with_min_lr_schedule_with_warmup
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wasserstein_number_loss import NumberTokenSpec, compute_chunk_number_loss

DEFAULT_MIN_PIXELS = 65536
DEFAULT_MAX_PIXELS = 262144


def trim_host_memory():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(value, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    os.replace(tmp.name, path)


def configure_processor_pixels(processor, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=DEFAULT_MAX_PIXELS):
    expected = {"shortest_edge": int(min_pixels), "longest_edge": int(max_pixels)}
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is not None:
        img_proc.size = dict(expected)
        if hasattr(img_proc, "min_pixels"):
            img_proc.min_pixels = int(min_pixels)
        if hasattr(img_proc, "max_pixels"):
            img_proc.max_pixels = int(max_pixels)
    return expected


def normalize_messages_and_load_images(messages, base_dir: Path):
    out = []
    for m in messages:
        m2 = copy.deepcopy(m)
        c = m2.get("content")
        if isinstance(c, list):
            new_c = []
            for p in c:
                if not isinstance(p, dict):
                    continue
                pt = p.get("type")
                if pt == "image":
                    raw_path = p.get("path") or p.get("image") or ""
                    if raw_path.startswith("file://"):
                        raw_path = raw_path[7:]
                    img_path = Path(raw_path) if os.path.isabs(raw_path) else (base_dir / raw_path).resolve()
                    if not img_path.is_file() and not os.path.isabs(raw_path):
                        alt = (base_dir.parent / raw_path).resolve()
                        if alt.is_file():
                            img_path = alt
                    with Image.open(img_path) as im:
                        rgb = im.convert("RGB").copy()
                    new_c.append({"type": "image", "image": rgb})
                elif pt == "text":
                    new_c.append({"type": "text", "text": str(p.get("text", ""))})
                else:
                    new_c.append({"type": "text", "text": f"[picture {p.get('number', '')}: {p.get('file', '')}]"})
            m2["content"] = new_c
        elif c is None:
            m2["content"] = ""
        for tc in m2.get("tool_calls", []):
            fn = tc.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.loads(fn["arguments"])
        out.append(m2)
    return out


def encode_cpt_row(row, base_dir: Path, processor, max_length: int):
    prompt = normalize_messages_and_load_images(row["prompt"], base_dir)
    completion = normalize_messages_and_load_images(row["completion"], base_dir)
    for m in completion:
        if isinstance(m.get("content"), list) and len(m["content"]) == 0:
            m["content"] = ""
    full = prompt + completion
    tools = row.get("tools") or []
    options = dict(tokenize=True, return_dict=True, return_tensors="pt")
    if tools:
        options["tools"] = tools

    enable_thinking = bool(row.get("with_reasoning", True))
    prefix = processor.apply_chat_template(
        prompt, add_generation_prompt=True, enable_thinking=enable_thinking, **options
    )
    encoded = processor.apply_chat_template(
        full, add_generation_prompt=False, enable_thinking=enable_thinking, **options
    )
    ids = encoded["input_ids"]
    seq_len = int(ids.shape[1])
    n = int(prefix["input_ids"].shape[1])
    if seq_len > max_length:
        return None, f"overlen:{seq_len}"
    if n >= seq_len:
        return None, f"empty_target:{n}>={seq_len}"
    if not ids[0, :n].equal(prefix["input_ids"][0]):
        return None, "prefix_mismatch"

    labels = ids.clone()
    labels[:, :n] = -100
    encoded["labels"] = labels
    sup_tokens = int((labels[:, 1:] != -100).sum().item())
    if sup_tokens <= 0:
        return None, "zero_sup"
    data = {k: v for k, v in encoded.items()}
    return data, None


def shifted_targets(labels):
    targets = labels[0, 1:]
    mask = targets.ne(-100)
    return mask.nonzero(as_tuple=False).squeeze(-1), targets[mask]


def build_epoch_schedule(entries, global_batch: int, world: int, seed: int, epoch: int, smoke_longest_first: bool = False):
    gas = global_batch // world
    n = len(entries)
    rng = random.Random(seed + 1009 * epoch)

    order = list(range(n))
    if smoke_longest_first:
        order.sort(key=lambda idx: -entries[idx][2])
    else:
        order.sort(key=lambda idx: entries[idx][2] * (0.88 + 0.24 * rng.random()))

    rem = n % global_batch
    pad = (global_batch - rem) % global_batch
    real_flags = [True] * n + [False] * pad
    if pad:
        order.extend(order[:pad])

    n_slabs = len(order) // world
    slabs = []
    for s in range(n_slabs):
        lo = s * world
        slab = [(order[lo + r], real_flags[lo + r]) for r in range(world)]
        rng.shuffle(slab)
        slabs.append(slab)

    if not smoke_longest_first:
        rng.shuffle(slabs)
    n_steps = n_slabs // gas
    return [slabs[st * gas : (st + 1) * gas] for st in range(n_steps)]


class RankCPTDataset(Dataset):
    def __init__(self, sources_meta, entries, rank_items, model_path: str, max_length: int):
        self.sources_meta = sources_meta
        self.entries = entries
        self.rank_items = rank_items
        self.model_path = model_path
        self.max_length = max_length
        self._processor = None
        self._files = None
        self._dummy = None

    def _init_worker_state(self):
        if self._processor is not None:
            return
        torch.set_num_threads(1)
        self._processor = AutoProcessor.from_pretrained(self.model_path, local_files_only=True)
        configure_processor_pixels(self._processor)
        self._files = [open(s["path"], "rb") for s in self.sources_meta]
        tok = self._processor.tokenizer
        dummy_ids = tok("ok", return_tensors="pt")["input_ids"]
        if dummy_ids.shape[1] < 4:
            pad_id = tok.eos_token_id or 0
            dummy_ids = torch.cat([dummy_ids, torch.full((1, 4 - dummy_ids.shape[1]), pad_id, dtype=torch.long)], dim=1)
        dummy_labels = dummy_ids.clone()
        dummy_labels[:, :-1] = -100
        self._dummy = {
            "input_ids": dummy_ids,
            "attention_mask": torch.ones_like(dummy_ids),
            "labels": dummy_labels,
        }

    def __len__(self):
        return len(self.rank_items)

    def __getitem__(self, idx):
        self._init_worker_state()
        entry_idx, real = self.rank_items[idx]
        src_idx, offset, _est_tok, _est_sup, _n_img = self.entries[entry_idx]
        fh = self._files[src_idx]
        fh.seek(offset)
        row = json.loads(fh.readline())
        base_dir = Path(self.sources_meta[src_idx]["base_dir"])
        try:
            tensors, err = encode_cpt_row(row, base_dir, self._processor, self.max_length)
        except Exception as exc:
            tensors, err = None, f"exc:{type(exc).__name__}:{str(exc)[:80]}"
        if tensors is None:
            return {
                "tensors": self._dummy,
                "real": False,
                "sup_tokens": 0,
                "seq_len": int(self._dummy["input_ids"].shape[1]),
                "skip_reason": err,
                "src_idx": src_idx,
            }
        sup_tokens = int((tensors["labels"][:, 1:] != -100).sum().item())
        return {
            "tensors": tensors,
            "real": bool(real),
            "sup_tokens": sup_tokens if real else 0,
            "seq_len": int(tensors["input_ids"].shape[1]),
            "skip_reason": None,
            "src_idx": src_idx,
        }


def selective_offload_count(seq_len: int) -> int:
    if seq_len < 53000:
        return 0
    if seq_len < 60000:
        return 16
    if seq_len < 67000:
        return 32
    if seq_len < 78000:
        return 48
    return 64


class SelectiveActivationOffload:
    def __init__(self, max_offload: int, min_bytes: int = 128 * 1024 * 1024):
        self.max_offload = max_offload
        self.min_bytes = min_bytes
        self.offloaded = 0
        self._ctx = None

    def __enter__(self):
        if self.max_offload <= 0:
            return self

        def pack(t):
            if (
                self.offloaded < self.max_offload
                and isinstance(t, torch.Tensor)
                and t.is_cuda
                and not isinstance(t, (torch.nn.Parameter, DTensor))
                and t.nbytes >= self.min_bytes
            ):
                self.offloaded += 1
                cpu = torch.empty(t.shape, dtype=t.dtype, device="cpu")
                cpu.copy_(t)
                return (True, t.device, cpu)
            return (False, t)

        def unpack(packed):
            if not packed[0]:
                return packed[1]
            _, dev, cpu = packed
            return cpu.to(dev)

        self._ctx = torch.autograd.graph.saved_tensors_hooks(pack, unpack)
        self._ctx.__enter__()
        return self

    def __exit__(self, *exc):
        if self._ctx is not None:
            res = self._ctx.__exit__(*exc)
            if self.offloaded > 0:
                trim_host_memory()
            return res


def move_adam_moments(optimizer, *, to_cpu: bool):
    for parameter, state in optimizer.state.items():
        if not isinstance(parameter, DTensor):
            continue
        for key in ("exp_avg", "exp_avg_sq"):
            moment = state.get(key)
            if moment is None:
                continue
            if to_cpu and isinstance(moment, DTensor):
                state[key] = moment.to_local().detach().to("cpu", copy=True)
            elif not to_cpu and not isinstance(moment, DTensor):
                state[key] = DTensor.from_local(
                    moment.to(parameter.device),
                    parameter.device_mesh,
                    parameter.placements,
                    run_check=False,
                    shape=parameter.shape,
                    stride=parameter.stride(),
                )


def build_model(path: Path, mesh, device, cpu_group, grad_ckpt=True):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(config, dtype=torch.float32, attn_implementation="sdpa")
    model.config.use_cache = False
    for name, param in model.named_parameters():
        param.requires_grad_(".visual." not in name or ".merger" in name)
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False)
    for module in model.modules():
        if type(module).__name__ == "Qwen3_5DecoderLayer":
            fully_shard(module, mesh=mesh, mp_policy=policy)
    fully_shard(model.model.language_model.embed_tokens, mesh=mesh, mp_policy=policy)
    fully_shard(model.lm_head, mesh=mesh, mp_policy=policy)
    fully_shard(model, mesh=mesh, mp_policy=policy)
    model.to_empty(device=device)
    state, buffers = {}, [None]
    if dist.get_rank() == 0:
        original = AutoModelForImageTextToText.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        )
        state = original.state_dict()
        buffers[0] = {name: value.detach().cpu().clone() for name, value in original.named_buffers()}
    set_model_state_dict(model, state, options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True))
    dist.broadcast_object_list(buffers, src=0, group=cpu_group)
    for name, value in model.named_buffers():
        value.copy_(buffers[0][name].to(value.device, value.dtype))
    if dist.get_rank() == 0:
        del original
    del buffers, state
    trim_host_memory()
    torch.cuda.empty_cache()
    return model.train()


class CompletionLoss:
    def __init__(self, head, chunk=256, use_ckpt=True, digit_ids_t=None, digit_vals_t=None):
        self.head = head
        self.chunk = chunk
        self.use_ckpt = use_ckpt
        self.digit_ids_t = digit_ids_t
        self.digit_vals_t = digit_vals_t
        self.targets = None
        self.tw = None
        self.dw = None
        self.dd = None
        self.sw = None
        self.sf = None
        self.ce_scale = 1.0
        self.num_scale = 0.0
        self.last_ce = 0.0
        self.last_num = 0.0

    def _chunk_ce_num(self, h, w, y, tw, dw, dd, sw, sf):
        logits = F.linear(h, w).float()
        ce = (F.cross_entropy(logits, y, reduction="none") * tw).sum()
        nl = compute_chunk_number_loss(logits, y, dw, dd, sw, sf, self.digit_ids_t, self.digit_vals_t)
        return torch.stack((ce, nl))

    def _chunk_ce(self, h, w, y, tw):
        logits = F.linear(h, w).float()
        return (F.cross_entropy(logits, y, reduction="none") * tw).sum()

    def __call__(self, hidden):
        if hidden.shape[:2] != (1, self.targets.numel()):
            raise ValueError(f"Supervised positions {hidden.shape[:2]} != targets {self.targets.numel()}")
        h0 = hidden[0]
        n = self.targets.numel()
        ce_acc = h0.new_zeros((), dtype=torch.float32)
        num_acc = h0.new_zeros((), dtype=torch.float32)
        do_num = bool(self.num_scale > 0.0 and self.digit_ids_t is not None and self.dw is not None)
        for lo in range(0, n, self.chunk):
            hi = min(n, lo + self.chunk)
            if do_num:
                if self.use_ckpt:
                    pair = checkpoint(self._chunk_ce_num, h0[lo:hi], self.head.weight, self.targets[lo:hi], self.tw[lo:hi], self.dw[lo:hi], self.dd[lo:hi], self.sw[lo:hi], self.sf[lo:hi], use_reentrant=False)
                else:
                    pair = self._chunk_ce_num(h0[lo:hi], self.head.weight, self.targets[lo:hi], self.tw[lo:hi], self.dw[lo:hi], self.dd[lo:hi], self.sw[lo:hi], self.sf[lo:hi])
                ce_acc = ce_acc + pair[0]
                num_acc = num_acc + pair[1]
            else:
                if self.use_ckpt:
                    ce_c = checkpoint(self._chunk_ce, h0[lo:hi], self.head.weight, self.targets[lo:hi], self.tw[lo:hi], use_reentrant=False)
                else:
                    ce_c = self._chunk_ce(h0[lo:hi], self.head.weight, self.targets[lo:hi], self.tw[lo:hi])
                ce_acc = ce_acc + ce_c
        self.last_ce = float(ce_acc.detach().item())
        self.last_num = float(num_acc.detach().item())
        total = ce_acc * self.ce_scale + num_acc * self.num_scale
        return total.reshape(1, 1, 1)


def save_checkpoint(root: Path, model, optimizer, scheduler, history, cpu_group, offload_adam: bool):
    rank = dist.get_rank()
    if offload_adam:
        move_adam_moments(optimizer, to_cpu=False)
    temp = [tempfile.mkdtemp(dir=root, prefix=".writing-") if rank == 0 else None]
    dist.broadcast_object_list(temp, src=0, group=cpu_group)
    staging = Path(temp[0])
    weights, moments = get_state_dict(model, optimizer)
    dcp.save({"model": weights, "optimizer": moments}, checkpoint_id=staging / "shards", process_group=cpu_group)
    dist.barrier()
    if rank == 0:
        step = history[-1]["step"]
        write_json(staging / "state.json", dict(step=step, scheduler=scheduler.state_dict(), history=history))
        staging.rename(root / f"step-{step}")
        retained = sorted(
            (p for p in root.glob("step-*") if (p / "state.json").is_file()),
            key=lambda p: int(p.name.split("-")[-1]),
        )
        for old in retained[:-2]:
            shutil.rmtree(old)
        print(f"[ckpt] Saved optimizer checkpoint at step {step}", flush=True)
    del weights, moments
    if offload_adam:
        move_adam_moments(optimizer, to_cpu=True)
    trim_host_memory()
    dist.barrier()


def restore_checkpoint(path: Path, model, optimizer, scheduler, cpu_group):
    state = json.loads((path / "state.json").read_text())
    weights, moments = get_state_dict(model, optimizer)
    loaded = {"model": weights, "optimizer": moments}
    dcp.load(loaded, checkpoint_id=path / "shards", process_group=cpu_group)
    set_state_dict(model, optimizer, model_state_dict=loaded["model"], optim_state_dict=loaded["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    return state["history"]


def export_model(base: Path, target: Path, model):
    t0 = time.monotonic()
    full = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if dist.get_rank() == 0:
        if target.exists():
            shutil.rmtree(target)
        staging = Path(tempfile.mkdtemp(dir=target.parent, prefix=".hf-"))
        precision = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}
        index = base / "model.safetensors.index.json"
        if index.exists():
            weight_map = json.loads(index.read_text())["weight_map"]
            expected_keys = {k for k in weight_map if not k.startswith("mtp.")}
            if set(full) != expected_keys:
                raise ValueError(f"Key mismatch on export: {len(full)} vs {len(expected_keys)}")
            shard_to_keys = {}
            for k, fname in weight_map.items():
                if not k.startswith("mtp."):
                    shard_to_keys.setdefault(fname, []).append(k)
            new_weight_map = {}
            total_size = 0
            for fname in sorted(shard_to_keys):
                shard_tensors = {}
                with safe_open(base / fname, framework="pt", device="cpu") as source:
                    for k in shard_to_keys[fname]:
                        dt = precision[source.get_slice(k).get_dtype()]
                        t = full.pop(k).to(dt).contiguous()
                        shard_tensors[k] = t
                        total_size += t.numel() * t.element_size()
                        new_weight_map[k] = fname
                save_file(shard_tensors, staging / fname, metadata={"format": "pt"})
                del shard_tensors
                gc.collect()
            write_json(staging / "model.safetensors.index.json", {"metadata": {"total_size": total_size}, "weight_map": new_weight_map})
        else:
            dtypes = {}
            with safe_open(base / "model.safetensors", framework="pt", device="cpu") as source:
                for key in source.keys():
                    dtypes[key] = source.get_slice(key).get_dtype()
            if set(full) != {k for k in dtypes if not k.startswith("mtp.")}:
                raise ValueError("Key mismatch on single export")
            tensors = {k: full.pop(k).to(precision[dtypes[k]]).contiguous() for k in list(full)}
            save_file(tensors, staging / "model.safetensors", metadata={"format": "pt"})
            del tensors
            gc.collect()
        AutoProcessor.from_pretrained(base, local_files_only=True).save_pretrained(staging)
        for name in ("config.json", "generation_config.json"):
            src = base / name
            if src.exists():
                shutil.copyfile(src, staging / name)
        staging.rename(target)
        print(f"[export] Exported HF model to {target} in {time.monotonic() - t0:.1f}s", flush=True)
    del full
    trim_host_memory()
    dist.barrier()


def train(args):
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=45))
    rank, world = dist.get_rank(), dist.get_world_size()

    if args.global_batch % world != 0:
        raise ValueError(f"global_batch ({args.global_batch}) must be divisible by world ({world})")
    gas = args.global_batch // world

    cpu_group = dist.new_group(backend="gloo", timeout=timedelta(minutes=45))
    if 0 < args.hsdp_shard < world and world % args.hsdp_shard == 0:
        rep = world // args.hsdp_shard
        mesh = init_device_mesh("cuda", (rep, args.hsdp_shard), mesh_dim_names=("dp_replicate", "dp_shard"))
    else:
        mesh = init_device_mesh("cuda", (world,))

    idx_obj = json.loads(args.index.read_text())
    sources_meta = idx_obj["sources"]
    entries = idx_obj["entries"]
    n_entries = len(entries)
    per_epoch = math.ceil(n_entries / args.global_batch)

    if args.max_steps > 0:
        total_steps = args.max_steps
        stop_step = args.max_steps
        epochs = math.ceil(stop_step / per_epoch)
    else:
        epochs = args.epochs
        total_steps = per_epoch * epochs
        stop_step = total_steps

    warmup = min(total_steps, math.ceil(total_steps * args.warmup_ratio))
    out = args.output
    checkpoints = out / "checkpoints"
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        checkpoints.mkdir(exist_ok=True)
        plan = dict(
            epochs=epochs,
            world=world,
            hsdp_shard=args.hsdp_shard,
            global_batch=args.global_batch,
            gradient_accumulation=gas,
            lr=args.lr,
            warmup_steps=warmup,
            total_steps=total_steps,
            max_length=args.max_length,
            n_entries=n_entries,
            n_sources=len(sources_meta),
            seed=args.seed,
            model=str(args.model),
            offload_adam_moments=args.offload_adam_moments,
            vision_tower_frozen=True,
            trainable="language_model+lm_head+visual_merger",
            loss="completion_only",
        )
        write_json(out / "run.json", plan)
        print("[plan]", json.dumps(plan), flush=True)
    dist.barrier()

    torch.manual_seed(args.seed)
    t_init = time.monotonic()
    model = build_model(args.model, mesh, device, cpu_group, grad_ckpt=args.gradient_checkpointing)
    decoder_layers = list(model.model.language_model.layers)
    if rank == 0:
        print(f"[init] dynamic grad_ckpt over {len(decoder_layers)} decoder layers", flush=True)
    _tok_w1 = AutoProcessor.from_pretrained(str(args.model), local_files_only=True).tokenizer
    _te_ids = _tok_w1.encode("</think>", add_special_tokens=False)
    think_end_id = int(_te_ids[0]) if len(_te_ids) == 1 else None
    num_spec = NumberTokenSpec(_tok_w1) if args.num_loss_weight > 0 else None
    digit_ids_t = torch.tensor(num_spec.digit_ids, dtype=torch.long, device=device) if num_spec is not None else None
    digit_vals_t = torch.arange(10, dtype=torch.float32, device=device) if num_spec is not None else None
    head_loss = CompletionLoss(model.lm_head, chunk=args.loss_chunk, use_ckpt=True, digit_ids_t=digit_ids_t, digit_vals_t=digit_vals_t)
    if rank == 0:
        print(f"[w1] think_loss_weight={args.think_loss_weight} num_loss_weight={args.num_loss_weight} think_end_id={think_end_id}", flush=True)
    model.lm_head.forward = head_loss
    params = [p for p in model.parameters() if p.requires_grad]
    if rank == 0:
        pcounts = dict(total=sum(p.numel() for p in model.parameters()), trainable=sum(p.numel() for p in params))
        write_json(out / "parameters.json", pcounts)
        print(f"[init] Model sharded & broadcast in {time.monotonic() - t_init:.1f}s: {json.dumps(pcounts)}", flush=True)

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, foreach=True)
    scheduler = get_cosine_with_min_lr_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup, num_training_steps=total_steps, min_lr_rate=0.1
    )

    previous = sorted(
        (p for p in checkpoints.glob("step-*") if (p / "state.json").is_file()),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    history = restore_checkpoint(previous[-1], model, optimizer, scheduler, cpu_group) if previous else []
    if args.offload_adam_moments:
        move_adam_moments(optimizer, to_cpu=True)
    trim_host_memory()
    start_step = len(history)
    if rank == 0 and start_step > 0:
        print(f"[resume] Resumed from step {start_step}", flush=True)

    head = model.lm_head.weight
    head_flat = head.to_local().detach().view(-1)
    probes = torch.arange(1024, device=device) * (head_flat.numel() - 1) // 1023
    initial_probe = head_flat[probes].clone()

    export_epochs_set = set()
    if args.export_epochs:
        for tok in args.export_epochs.split(","):
            tok = tok.strip()
            if tok:
                export_epochs_set.add(int(tok))

    global_step = 0
    total_skipped = 0

    for epoch in range(epochs):
        steps_slabs = build_epoch_schedule(
            entries, args.global_batch, world, args.seed, epoch,
            smoke_longest_first=(args.smoke_longest_first and epoch == 0),
        )
        epoch_end_step = global_step + len(steps_slabs)
        if epoch_end_step <= start_step:
            global_step = epoch_end_step
            continue

        skip_steps_in_epoch = max(0, start_step - global_step)
        active_slabs = steps_slabs[skip_steps_in_epoch:]
        if args.max_steps > 0:
            rem_steps = stop_step - (global_step + skip_steps_in_epoch)
            active_slabs = active_slabs[: max(0, rem_steps)]
        if not active_slabs:
            break

        rank_items = [slab[rank] for step_slabs in active_slabs for slab in step_slabs]
        ds = RankCPTDataset(sources_meta, entries, rank_items, str(args.model), args.max_length)
        loader = DataLoader(
            ds,
            batch_size=None,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
            persistent_workers=False,
        )
        loader_iter = iter(loader)
        global_step += skip_steps_in_epoch

        for _step_i in range(len(active_slabs)):
            global_step += 1
            started = time.monotonic()

            step_items = [next(loader_iter) for _ in range(gas)]
            t_data = time.monotonic() - started

            local_sup = sum(it["sup_tokens"] for it in step_items)
            local_skip = sum(1 for it in step_items if it["skip_reason"] is not None)
            max_seq = max(it["seq_len"] for it in step_items)

            counts = torch.tensor([local_sup, local_skip, max_seq], dtype=torch.long, device=device)
            sup_and_skip = counts[:2].clone()
            dist.all_reduce(sup_and_skip, op=dist.ReduceOp.SUM)
            max_seq_t = counts[2:].clone()
            dist.all_reduce(max_seq_t, op=dist.ReduceOp.MAX)

            token_count = int(sup_and_skip[0].item())
            step_skipped = int(sup_and_skip[1].item())
            step_max_seq = int(max_seq_t[0].item())
            total_skipped += step_skipped

            if token_count <= 0:
                if rank == 0:
                    print(f"[warn] step {global_step}: token_count=0, skipping update", flush=True)
                continue

            local_loss = torch.zeros((), dtype=torch.float64, device=device)
            local_num_loss = torch.zeros((), dtype=torch.float64, device=device)
            local_num_cnt = torch.zeros((), dtype=torch.long, device=device)
            for m_idx, item in enumerate(step_items):
                is_last = (m_idx == gas - 1)
                if args.no_all_reduce_accum and hasattr(model, "set_requires_all_reduce"):
                    model.set_requires_all_reduce(is_last)
                row = {k: v.to(device, non_blocking=True) for k, v in item["tensors"].items()}
                seq_len = item["seq_len"]
                if args.gradient_checkpointing and decoder_layers:
                    if args.dynamic_ckpt:
                        n_ckpt = 0 if seq_len <= 8500 else (32 if seq_len <= 16000 else (48 if seq_len <= 24000 else len(decoder_layers)))
                    else:
                        n_ckpt = len(decoder_layers)
                    for li, lyr in enumerate(decoder_layers):
                        lyr.gradient_checkpointing = (li < n_ckpt)
                if seq_len >= 50000:
                    torch.cuda.empty_cache()
                positions, y = shifted_targets(row.pop("labels"))
                y_ids = y.tolist()
                L_y = len(y_ids)
                code_mask = [True] * L_y
                if think_end_id is not None:
                    try:
                        k_te = y_ids.index(think_end_id)
                        code_mask = [False] * (k_te + 1) + [True] * (L_y - k_te - 1)
                    except ValueError:
                        pass
                head_loss.targets = y
                head_loss.tw = torch.tensor([1.0 if cm else args.think_loss_weight for cm in code_mask], dtype=torch.float32, device=device)
                if num_spec is not None and item["real"]:
                    dw, dd, sw, sf, n_lit = num_spec.build_sample_tensors(y_ids, code_mask=code_mask)
                    head_loss.dw = dw.to(device, non_blocking=True)
                    head_loss.dd = dd.to(device, non_blocking=True)
                    head_loss.sw = sw.to(device, non_blocking=True)
                    head_loss.sf = sf.to(device, non_blocking=True)
                else:
                    n_lit = 0
                    head_loss.dw = head_loss.dd = head_loss.sw = head_loss.sf = None
                head_loss.ce_scale = (world / token_count) if item["real"] else 0.0
                head_loss.num_scale = (args.num_loss_weight * world / args.global_batch) if (item["real"] and n_lit > 0 and args.num_loss_weight > 0) else 0.0
                min_b = 64 * 1024 * 1024 if seq_len >= 67000 else (96 * 1024 * 1024 if seq_len >= 53000 else 128 * 1024 * 1024)
                with SelectiveActivationOffload(selective_offload_count(seq_len), min_bytes=min_b):
                    loss = model(**row, logits_to_keep=positions, use_cache=False).logits.sum()
                    if "pixel_values" not in row:
                        loss = loss + 0.0 * sum(p.sum() for p in model.model.visual.merger.parameters() if p.requires_grad)
                loss.backward()
                if rank == 0 and args.max_steps > 0 and global_step == 1:
                    print(f"  [step1 mb {m_idx+1}/{gas}] seq={seq_len} peak={torch.cuda.max_memory_allocated(device)/(1024**3):.1f}G elapsed={time.monotonic()-started:.1f}s", flush=True)
                if item["real"]:
                    local_loss += head_loss.last_ce
                    if n_lit > 0:
                        local_num_loss += head_loss.last_num
                        local_num_cnt += 1
                del row, loss
                if seq_len >= 50000:
                    torch.cuda.empty_cache()

            head_loss.targets = head_loss.tw = head_loss.dw = head_loss.dd = head_loss.sw = head_loss.sf = None
            dist.all_reduce(local_loss, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_num_loss, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_num_cnt, op=dist.ReduceOp.SUM)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            norm = float(norm.full_tensor() if hasattr(norm, "full_tensor") else norm)
            mean_loss = float(local_loss.item() / token_count)
            if not math.isfinite(norm) or not math.isfinite(mean_loss):
                raise RuntimeError(f"Non-finite gradient/loss at step {global_step}: norm={norm}, loss={mean_loss}")

            lr_now = scheduler.get_last_lr()[0]
            if args.offload_adam_moments:
                move_adam_moments(optimizer, to_cpu=False)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if args.offload_adam_moments:
                move_adam_moments(optimizer, to_cpu=True)
                trim_host_memory()

            head_delta = (head.to_local().detach().view(-1)[probes] - initial_probe).abs().max()
            peak_local = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            maxima = torch.stack((head_delta, head_delta.new_tensor(peak_local)))
            dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
            dh_val, peak_gib = float(maxima[0]), float(maxima[1])
            step_s = time.monotonic() - started

            rec = dict(
                step=global_step,
                epoch=epoch + 1,
                loss=round(mean_loss, 6),
                grad_norm=round(norm, 5),
                lr=lr_now,
                tokens=token_count,
                max_seq=step_max_seq,
                skipped=step_skipped,
                data_s=round(t_data, 2),
                step_s=round(step_s, 2),
                peak_gpu_gib=round(peak_gib, 2),
                head_update=round(dh_val, 6),
            )
            history.append(rec)
            if rank == 0:
                print(
                    f"step {global_step:4d}/{total_steps} (ep {epoch+1}) | loss={mean_loss:.5f} | "
                    f"gnorm={norm:.3f} | lr={lr_now:.2e} | sup_tok={token_count:6d} | max_seq={step_max_seq:5d} | "
                    f"skip={step_skipped} | num={float(local_num_loss.item())/max(1, int(local_num_cnt.item())):.5f} | data={t_data:.2f}s | step={step_s:.2f}s | peak={peak_gib:.1f}G | dh={dh_val:.6f}",
                    flush=True,
                )
                with (out / "metrics.jsonl").open("a") as mf:
                    mf.write(json.dumps(rec) + "\n")

            if args.save_every > 0 and global_step % args.save_every == 0 and global_step < stop_step:
                save_checkpoint(checkpoints, model, optimizer, scheduler, history, cpu_group, args.offload_adam_moments)

            if global_step >= stop_step:
                break

        del loader_iter, loader, ds
        trim_host_memory()

        ep_num = epoch + 1
        should_export = (not args.no_export and args.max_steps == 0) and (
            not export_epochs_set or ep_num in export_epochs_set or ep_num == epochs
        )
        if should_export:
            save_checkpoint(checkpoints, model, optimizer, scheduler, history, cpu_group, args.offload_adam_moments)
            export_model(args.model, out / f"epoch-{ep_num}", model)
            if rank == 0:
                ep_hist = [h for h in history if h["epoch"] == ep_num]
                receipt = dict(
                    epoch=ep_num,
                    optimizer_steps=global_step,
                    avg_loss=round(sum(h["loss"] for h in ep_hist) / max(1, len(ep_hist)), 6),
                    last_loss=ep_hist[-1]["loss"] if ep_hist else None,
                    total_supervised_tokens=sum(h["tokens"] for h in history),
                    total_skipped=total_skipped,
                    lr_end=history[-1]["lr"],
                    head_update=history[-1]["head_update"],
                    peak_gpu_gib=max(h["peak_gpu_gib"] for h in history),
                )
                write_json(out / f"epoch-{ep_num}.json", receipt)
                if ep_num == epochs:
                    write_json(out / "completed.json", receipt)
                print(f"[epoch-{ep_num}] DONE: {json.dumps(receipt)}", flush=True)
            dist.barrier()

        if global_step >= stop_step:
            break

    dist.barrier()
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--global-batch", type=int, default=256)
    p.add_argument("--hsdp-shard", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.0e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--max-length", type=int, default=32768)
    p.add_argument("--loss-chunk", type=int, default=256)
    p.add_argument("--think-loss-weight", type=float, default=0.6)
    p.add_argument("--num-loss-weight", type=float, default=0.25)
    p.add_argument("--num-workers", type=int, default=3)
    p.add_argument("--prefetch-factor", type=int, default=2)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--export-epochs", type=str, default="")
    p.add_argument("--offload-adam-moments", action="store_true", default=False)
    p.add_argument("--smoke-longest-first", action="store_true", default=False)
    p.add_argument("--gradient-checkpointing", action="store_true", default=True)
    p.add_argument("--no-export", action="store_true", default=False)
    p.add_argument("--dynamic-ckpt", action="store_true", default=False)
    p.add_argument("--no-all-reduce-accum", action="store_true", default=False)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
