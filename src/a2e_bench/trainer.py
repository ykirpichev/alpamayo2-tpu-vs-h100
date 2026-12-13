"""Unified Alpamayo 2 Edge for Robotics SFT benchmark trainer (CUDA H100 & TorchTPU v6e).

Implements identical hyperparameters to NVlabs/alpamayo-recipes (sft_indoor.yaml):
- 16 unreached parameters frozen
- Per-module LR multipliers: LM 1.0x (1e-5), visual/projector 0.1x (1e-6), expert 4.0x (4e-5)
- Weight decay 0.1 on all trainable parameters
- AdamW betas=(0.9, 0.95), eps=1e-8, max_grad_norm=1.0
- Linear warmup + cosine schedule (lr_schedule_steps=12000, min_lr_factor=0.01)
- BF16 forward/backward computation with FP32 master weights and FP32 flow-matching loss

Supports two optimizer modes:
- `device_adamw`: FP32 master weights + AdamW on accelerator (fast on 80 GB H100)
- `host_adamw`:   FP32 master weights + AdamW in host RAM; accelerator holds BF16 params
                  and BF16 gradients (fits 2.6B VLA cleanly in 32 GB TPU v6e-1 HBM)

Supports two forward modes:
- `dense`:        Static-shape dense batched SDPA (works identically on TPU v6e and H100)
- `packed_flash`: Official NVlabs packed varlen FlashAttention-2 (H100 peak-speed baseline)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from a2e_bench.dataset import FixedShapeCollator, RoboticsSampleDataset, generate_prepared_dataset
from a2e_bench.dense_forward import (
    _run_backbone_and_expert,
    dense_flow_matching_loss,
    draw_flow,
    freeze_unreached_parameters,
)

PINNED_MODEL_REPO = "nvidia/Alpamayo2-Edge-Robotics"
PINNED_MODEL_REV = "633166207f038c0f2f986b98bb2237e081f07c0d"

LR_MULTIPLIERS = {
    "vlm.model.visual": 0.1,
    "vlm.model.projector": 0.1,
    "expert": 4.0,
}


def warmup_cosine_factor(step: int, warmup_steps: int, schedule_steps: int, min_factor: float = 0.01) -> float:
    if step < warmup_steps:
        return 1.0 if warmup_steps <= 1 else step / (warmup_steps - 1)
    progress = min(1.0, (step - warmup_steps) / max(1, schedule_steps - warmup_steps))
    return min_factor + (1.0 - min_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_param_groups(
    model: torch.nn.Module,
    base_lr: float = 1.0e-5,
    weight_decay: float = 0.1,
    lr_multipliers: dict[str, float] = LR_MULTIPLIERS,
) -> list[dict[str, Any]]:
    """Group trainable parameters by prefix learning-rate multiplier (exact NVlabs logic)."""
    by_rate: dict[float, list[tuple[str, torch.nn.Parameter]]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        prefix = max((k for k in lr_multipliers if name.startswith(k)), key=len, default=None)
        rate = base_lr * (1.0 if prefix is None else lr_multipliers[prefix])
        by_rate.setdefault(rate, []).append((name, param))
    ordered = sorted(by_rate.items(), key=lambda item: item[0] != base_lr)
    return [
        {
            "names": [n for n, _ in items],
            "params": [p for _, p in items],
            "lr": rate,
            "base_lr": rate,
            "weight_decay": weight_decay,
        }
        for rate, items in ordered
    ]


class HostMasterAdamW:
    """FP32 master weights + AdamW on CPU; device holds BF16 working weights & gradients.

    Peak accelerator memory for a 2.6B model is only ~10.4 GB (weights + grads) + activations,
    fitting comfortably inside a single Cloud TPU v6e chip's 32 GB HBM.

    Packs each LR param group into a contiguous 1D FP32 master buffer with reusable CPU
    staging buffers and chunked BF16 PCIe transfers so host AdamW avoids per-step mmap
    page faults and per-tensor D2H/H2D overhead while preserving exact FP32 AdamW math.
    """

    TRANSFER_CHUNK_PARAMS = 32

    def __init__(
        self,
        groups: list[dict[str, Any]],
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ) -> None:
        self.group_chunks: list[list[tuple[int, int, list[tuple[torch.nn.Parameter, int, int]]]]] = []
        self.flat_masters: list[torch.nn.Parameter] = []
        self.flat_grads: list[torch.Tensor] = []
        self.flat_bf16_bufs: list[torch.Tensor] = []
        self._step_idx = 0
        opt_groups: list[dict[str, Any]] = []

        for g in groups:
            params: list[torch.nn.Parameter] = list(g["params"])
            if not params:
                continue
            total = sum(p.numel() for p in params)
            flat_m = torch.empty(total, dtype=torch.float32, device="cpu")
            slices: list[tuple[int, int]] = []
            off = 0
            for p in params:
                n = p.numel()
                flat_m[off : off + n].copy_(p.detach().to("cpu").float().reshape(-1))
                slices.append((off, off + n))
                off += n
            master_param = torch.nn.Parameter(flat_m, requires_grad=True)
            flat_g = torch.zeros(total, dtype=torch.float32, device="cpu")
            flat_bf16 = torch.empty(total, dtype=params[0].dtype, device="cpu")

            chunks: list[tuple[int, int, list[tuple[torch.nn.Parameter, int, int]]]] = []
            for ci in range(0, len(params), self.TRANSFER_CHUNK_PARAMS):
                c_params = params[ci : ci + self.TRANSFER_CHUNK_PARAMS]
                c_slices = slices[ci : ci + self.TRANSFER_CHUNK_PARAMS]
                c_start = c_slices[0][0]
                c_end = c_slices[-1][1]
                rel = [(p, s - c_start, e - c_start) for p, (s, e) in zip(c_params, c_slices, strict=True)]
                chunks.append((c_start, c_end, rel))

            self.group_chunks.append(chunks)
            self.flat_masters.append(master_param)
            self.flat_grads.append(flat_g)
            self.flat_bf16_bufs.append(flat_bf16)
            opt_groups.append(
                {
                    "params": [master_param],
                    "lr": g["lr"],
                    "base_lr": g["base_lr"],
                    "weight_decay": g["weight_decay"],
                }
            )
        # foreach=False runs fused in-place C++/OpenMP AdamW on 3 contiguous tensors with zero temp allocations.
        self.opt = torch.optim.AdamW(opt_groups, betas=betas, eps=eps, foreach=False)
        print(
            f"HostMasterAdamW initialized: groups={len(self.flat_masters)} "
            f"chunks={sum(len(c) for c in self.group_chunks)} cpu_threads={torch.get_num_threads()}",
            flush=True,
        )

    def set_lr_factor(self, factor: float) -> float:
        for g in self.opt.param_groups:
            g["lr"] = g["base_lr"] * factor
        return float(self.opt.param_groups[0]["lr"])

    def step(self, max_grad_norm: float = 1.0) -> float:
        t0 = time.perf_counter()
        for flat_g, chunks in zip(self.flat_grads, self.group_chunks, strict=True):
            for c_start, c_end, rel in chunks:
                dev_grads = [
                    p.grad.detach().reshape(-1)
                    if p.grad is not None
                    else torch.zeros(e - s, dtype=p.dtype, device=p.device)
                    for p, s, e in rel
                ]
                cpu_chunk = (dev_grads[0] if len(dev_grads) == 1 else torch.cat(dev_grads, dim=0)).to("cpu")
                flat_g[c_start:c_end].copy_(cpu_chunk)
                for p, _, _ in rel:
                    p.grad = None
        for m, flat_g in zip(self.flat_masters, self.flat_grads, strict=True):
            m.grad = flat_g
        t1 = time.perf_counter()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.flat_masters, max_grad_norm))
        self.opt.step()
        t2 = time.perf_counter()

        with torch.no_grad():
            for m, flat_bf16, chunks in zip(self.flat_masters, self.flat_bf16_bufs, self.group_chunks, strict=True):
                flat_bf16.copy_(m.detach())
                for c_start, c_end, rel in chunks:
                    dev = rel[0][0].device
                    dev_chunk = flat_bf16[c_start:c_end].to(device=dev)
                    for p, s, e in rel:
                        p.copy_(dev_chunk[s:e].view_as(p))
        t3 = time.perf_counter()

        if self._step_idx < 3:
            print(
                f"  [host_adamw step {self._step_idx}] d2h={t1-t0:.2f}s adam={t2-t1:.2f}s h2d={t3-t2:.2f}s",
                flush=True,
            )
        self._step_idx += 1
        return grad_norm


class DeviceMasterAdamW:
    """FP32 master weights + fused/standard AdamW on device; BF16 working weights on device.

    Matches DeepSpeed ZeRO-2 precision semantics on a single 80 GB H100 (BF16 compute,
    FP32 master copy & AdamW moments) without DeepSpeed multi-process overhead.
    """

    def __init__(
        self,
        groups: list[dict[str, Any]],
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        fused: bool = True,
    ) -> None:
        self.dev_params: list[torch.nn.Parameter] = []
        self.master_params: list[torch.nn.Parameter] = []
        opt_groups: list[dict[str, Any]] = []
        for g in groups:
            masters = [
                p.detach().to(device=p.device, dtype=torch.float32).clone().requires_grad_(True)
                for p in g["params"]
            ]
            self.dev_params.extend(g["params"])
            self.master_params.extend(masters)
            opt_groups.append(
                {
                    "params": masters,
                    "lr": g["lr"],
                    "base_lr": g["base_lr"],
                    "weight_decay": g["weight_decay"],
                }
            )
        kwargs: dict[str, Any] = {"betas": betas, "eps": eps}
        if fused and self.master_params and self.master_params[0].is_cuda:
            kwargs["fused"] = True
        self.opt = torch.optim.AdamW(opt_groups, **kwargs)

    def set_lr_factor(self, factor: float) -> float:
        for g in self.opt.param_groups:
            g["lr"] = g["base_lr"] * factor
        return float(self.opt.param_groups[0]["lr"])

    def step(self, max_grad_norm: float = 1.0) -> float:
        grads_to_clip: list[torch.nn.Parameter] = []
        for m, p in zip(self.master_params, self.dev_params, strict=True):
            if p.grad is None:
                m.grad = None
            else:
                m.grad = p.grad.detach().to(torch.float32)
                grads_to_clip.append(m)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(grads_to_clip, max_grad_norm))
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for m, p in zip(self.master_params, self.dev_params, strict=True):
                p.copy_(m.detach().to(dtype=p.dtype))
                p.grad = None
        return grad_norm


_INTERPOLATE_PATCHED = False


def install_tpu_interpolate_patch() -> None:
    """Bridge F.interpolate(..., antialias=True) via CPU FP32 for TorchTPU.

    TorchTPU (libtpu 0.0.50) does not yet implement aten::_upsample_bilinear2d_aa,
    and PyTorch CPU's antialiased bilinear kernel requires FP32 (not BF16).
    Cosmos3EdgeVisionEmbeddings calls antialiased bilinear interpolation only on its
    small (~3 MB) 2D learned position-embedding table. Bridging through CPU FP32
    preserves exact antialiased forward and autograd backward values with negligible (<1 ms) overhead.
    """
    global _INTERPOLATE_PATCHED
    if _INTERPOLATE_PATCHED:
        return
    import torch.nn.functional as F

    orig_interpolate = F.interpolate

    def _tpu_safe_interpolate(input, *args, **kwargs):
        if kwargs.get("antialias", False) and isinstance(input, torch.Tensor) and input.device.type == "tpu":
            dev = input.device
            orig_dtype = input.dtype
            cpu_in = input.to(device="cpu", dtype=torch.float32)
            out = orig_interpolate(cpu_in, *args, **kwargs)
            return out.to(device=dev, dtype=orig_dtype)
        return orig_interpolate(input, *args, **kwargs)

    F.interpolate = _tpu_safe_interpolate
    _INTERPOLATE_PATCHED = True


def resolve_device(backend: str) -> torch.device:
    if backend == "tpu":
        import torch_tpu  # noqa: F401  registers "tpu" device

        install_tpu_interpolate_patch()
        return torch.device("tpu")
    if backend == "cuda":
        return torch.device("cuda")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "tpu":
        import torch_tpu

        if hasattr(torch_tpu, "tpu") and hasattr(torch_tpu.tpu, "synchronize"):
            torch_tpu.tpu.synchronize()
        elif hasattr(torch_tpu, "synchronize"):
            torch_tpu.synchronize()
        else:
            # Fallback barrier via scalar transfer
            torch.zeros(1, device=device).cpu()


def enable_vision_grad_ckpt(model: torch.nn.Module) -> int:
    """Enable gradient checkpointing on the VLM vision encoder to fit larger MB in 32 GB HBM."""
    visual = model.vlm.model.visual
    try:
        if hasattr(visual, "gradient_checkpointing_enable"):
            visual.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
    except Exception:
        pass
    n_native = sum(1 for m in visual.modules() if getattr(m, "gradient_checkpointing", False))
    if n_native > 0:
        return n_native

    blocks = None
    for attr_path in (("blocks",), ("encoder", "layers"), ("layers",)):
        cur: Any = visual
        for attr in attr_path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if isinstance(cur, torch.nn.ModuleList) and len(cur) > 0:
            blocks = cur
            break
    if blocks is None:
        return 0

    from torch.utils.checkpoint import checkpoint as _ckpt

    for blk in blocks:
        orig_fwd = blk.forward

        def _make_ckpt_fwd(fn):
            def _wrapped(*args, **kwargs):
                if torch.is_grad_enabled():
                    return _ckpt(fn, *args, use_reentrant=False, **kwargs)
                return fn(*args, **kwargs)

            return _wrapped

        blk.forward = _make_ckpt_fwd(orig_fwd)
    return len(blocks)


def restore_rotary_buffers_fp32(model: torch.nn.Module) -> None:
    """Keep rotary inv_freq buffers in FP32 after moving/casting model to BF16."""
    for module in model.modules():
        if not isinstance(getattr(module, "inv_freq", None), torch.Tensor):
            continue
        with torch.device("cpu"):
            fresh = type(module)(module.config)
        for name, value in fresh.named_buffers(recurse=False):
            if value.is_floating_point():
                cur = getattr(module, name)
                setattr(module, name, value.to(device=cur.device, dtype=torch.float32))


def move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device, keep_grid_on_cpu: bool = False) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in batch.items():
        if not isinstance(v, torch.Tensor):
            out[k] = v
        elif keep_grid_on_cpu and k == "image_grid_thw":
            out[k] = v
        elif torch.is_floating_point(v):
            out[k] = v.to(device=device, dtype=torch.float32)
        else:
            out[k] = v.to(device=device)
    return out


def packed_forward_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    action_mean: torch.Tensor,
    action_std: torch.Tensor,
    flow_generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Official NVlabs packed forward pass using model._encode_observation and model._velocity."""
    from alpamayo2_edge_robotics.models.expert import ActionInputs

    embodiment_id = batch["embodiment_id"]
    waypoints = batch["waypoints"]
    action_inputs = ActionInputs(
        embodiment_id=embodiment_id,
        action_interval_s=batch["action_interval_s"],
        pose_history=batch["pose_history"],
        pose_history_mask=batch["pose_history_mask"],
        pose_history_time_s=batch["pose_history_time_s"],
        pose_history_time_mask=batch["pose_history_time_mask"],
    )
    mean = action_mean[embodiment_id][:, None, :]
    std = action_std[embodiment_id][:, None, :]
    target = (waypoints.float() - mean) / std
    flow_time, noise = draw_flow(target, generator=flow_generator)
    noisy = flow_time * target + (1.0 - flow_time) * noise
    prefix, next_pos = model._encode_observation(
        {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
            "mm_token_type_ids": batch["mm_token_type_ids"],
            "pixel_values": batch["pixel_values"],
            "image_grid_thw": batch["image_grid_thw"],
        }
    )
    velocity = model._velocity(noisy, flow_time, action_inputs, prefix, next_pos)
    return ((velocity.float() - (target - noise)) ** 2).mean(dim=(1, 2)).mean()


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = resolve_device(args.backend)
    t_start_total = time.perf_counter()

    # 1. Generate deterministic prepared robotics dataset if needed
    data_dir = generate_prepared_dataset(
        args.data_dir,
        num_episodes=args.num_episodes,
        rows_per_episode=args.rows_per_episode,
        seed=args.seed,
    )
    dataset = RoboticsSampleDataset(
        data_dir,
        last_row_extra_copies=5,
        full_history_only=args.full_history_only,
    )

    # 2. Load released Alpamayo2-Edge-Robotics checkpoint in BF16
    from alpamayo2_edge_robotics.models.alpamayo2_edge_robotics import Alpamayo2EdgeRobotics
    from alpamayo2_edge_robotics.processor import Alpamayo2EdgeRoboticsProcessor

    attn_impl = "flash_attention_2" if args.mode == "packed_flash" else "sdpa"
    t_load0 = time.perf_counter()
    model = Alpamayo2EdgeRobotics.from_pretrained(
        args.model_dir,
        dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        local_files_only=os.path.isdir(args.model_dir),
    )
    frozen = freeze_unreached_parameters(model)
    model.to(device=device, dtype=torch.bfloat16)
    restore_rotary_buffers_fp32(model)
    model.train()
    if args.grad_ckpt:
        n_vis_gc = enable_vision_grad_ckpt(model)
        print(f"Vision gradient checkpointing enabled (modules={n_vis_gc})", flush=True)
    load_s = time.perf_counter() - t_load0

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    # 3. Build optimizer (FP32 master weights)
    groups = build_param_groups(model, base_lr=args.lr, weight_decay=args.weight_decay)
    if args.optimizer == "host_adamw":
        opt = HostMasterAdamW(groups, betas=(0.9, 0.95), eps=1e-8)
    else:
        opt = DeviceMasterAdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=(device.type == "cuda"))

    # 4. DataLoader with deterministic sample order
    processor = Alpamayo2EdgeRoboticsProcessor(args.model_dir)
    # Use CPU-side rope helper by temporarily referencing model.vlm.model (get_rope_index uses config + input tensors only)
    collator = FixedShapeCollator(
        processor=processor,
        model_config=model.config,
        embodiment="indoor",
        pad_to_len=args.pad_to_len if args.mode == "dense" else None,
        precompute_static_indices=(args.mode == "dense"),
        vlm_model_for_rope=model.vlm.model if args.mode == "dense" else None,
    )

    if args.global_batch_size % args.micro_batch_size != 0:
        raise ValueError("global_batch_size must be divisible by micro_batch_size")
    grad_accum = args.global_batch_size // args.micro_batch_size

    gen = torch.Generator().manual_seed(args.seed)
    sampler = torch.utils.data.RandomSampler(dataset, replacement=True, num_samples=args.steps * args.global_batch_size, generator=gen)
    loader = DataLoader(
        dataset,
        batch_size=args.micro_batch_size,
        sampler=sampler,
        collate_fn=collator,
        num_workers=0 if args.prebatch else args.num_workers,
        drop_last=True,
        pin_memory=(device.type == "cuda" and not args.prebatch),
    )
    loader_iter = iter(loader)

    action_mean = torch.tensor(model.config.action_mean, dtype=torch.float32, device=device)
    action_std = torch.tensor(model.config.action_std, dtype=torch.float32, device=device)
    flow_gen = torch.Generator().manual_seed(args.seed + 1000)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Optionally pre-fetch all batches into RAM when --prebatch is set to isolate pure accelerator speed
    prebatched: list[dict[str, torch.Tensor]] | None = None
    if args.prebatch:
        t_pb = time.perf_counter()
        prebatched = [next(loader_iter) for _ in range(args.steps * grad_accum)]
        print(f"Pre-collated {len(prebatched)} micro-batches in {time.perf_counter() - t_pb:.2f}s", flush=True)

    step_records: list[dict[str, Any]] = []
    batch_cursor = 0
    seq_lens_seen: set[int] = set()
    vis_patches_seen: set[int] = set()

    core_fn = None
    compile_backend: str | None = None
    if args.compile and args.mode == "dense":
        if device.type == "tpu":
            avail = list(torch._dynamo.list_backends())
            for cand in ("tpu", "torch_tpu", "openxla", "aot_eager"):
                if cand in avail:
                    compile_backend = cand
                    break
            else:
                compile_backend = "tpu"
            print(f"torch.compile TPU backend={compile_backend} (available={avail})", flush=True)
        else:
            compile_backend = "inductor"
        core_fn = torch.compile(_run_backbone_and_expert, backend=compile_backend, dynamic=False)

    print(
        f"Starting run '{args.run_name}': backend={args.backend} mode={args.mode} "
        f"opt={args.optimizer} grad_ckpt={args.grad_ckpt} compile={args.compile} "
        f"mb={args.micro_batch_size} accum={grad_accum} gbs={args.global_batch_size} "
        f"steps={args.steps} trainable={trainable_params/1e9:.3f}B/{total_params/1e9:.3f}B frozen={len(frozen)}",
        flush=True,
    )

    for step in range(args.steps):
        lr_factor = warmup_cosine_factor(step, args.warmup_steps, args.lr_schedule_steps, 0.01)
        lr_now = opt.set_lr_factor(lr_factor)

        sync_device(device)
        t_step0 = time.perf_counter()
        t_data_acc = 0.0
        t_fwdbwd_acc = 0.0
        loss_accum: torch.Tensor | None = None

        for _ in range(grad_accum):
            t_d0 = time.perf_counter()
            if prebatched is not None:
                raw_batch = prebatched[batch_cursor]
                batch_cursor += 1
            else:
                raw_batch = next(loader_iter)
            seq_lens_seen.add(int(raw_batch["input_ids"].shape[1]))
            vis_patches_seen.add(int(raw_batch["pixel_values"].shape[0]))
            batch = move_batch_to_device(raw_batch, device, keep_grid_on_cpu=False)
            t_data_acc += time.perf_counter() - t_d0

            t_fb0 = time.perf_counter()
            if args.mode == "dense":
                loss = dense_flow_matching_loss(
                    model,
                    batch,
                    grad_ckpt=args.grad_ckpt,
                    flow_generator=flow_gen,
                    action_mean=action_mean,
                    action_std=action_std,
                    core_fn=core_fn,
                )
            else:
                loss = packed_forward_loss(
                    model,
                    batch,
                    action_mean=action_mean,
                    action_std=action_std,
                    flow_generator=flow_gen,
                )
            scaled_loss = loss / grad_accum
            scaled_loss.backward()
            sync_device(device)
            t_fwdbwd_acc += time.perf_counter() - t_fb0
            loss_accum = loss.detach() if loss_accum is None else (loss_accum + loss.detach())

        loss_sum = float(loss_accum.cpu()) / grad_accum if loss_accum is not None else 0.0

        t_opt0 = time.perf_counter()
        grad_norm = opt.step(max_grad_norm=1.0)
        sync_device(device)
        t_opt = time.perf_counter() - t_opt0
        t_step = time.perf_counter() - t_step0

        rec = {
            "step": step,
            "loss": round(loss_sum, 6),
            "grad_norm": round(grad_norm, 6),
            "lr": lr_now,
            "step_s": round(t_step, 4),
            "data_s": round(t_data_acc, 4),
            "fwd_bwd_s": round(t_fwdbwd_acc, 4),
            "opt_s": round(t_opt, 4),
            "samples_per_s": round(args.global_batch_size / max(t_step, 1e-6), 4),
        }
        step_records.append(rec)
        print(
            f"step {step:02d}/{args.steps} | loss={rec['loss']:.4f} gn={rec['grad_norm']:.3f} "
            f"step={rec['step_s']:.2f}s (fb={rec['fwd_bwd_s']:.2f}s opt={rec['opt_s']:.2f}s data={rec['data_s']:.2f}s) "
            f"thru={rec['samples_per_s']:.2f} samp/s",
            flush=True,
        )

    # Steady-state excludes initial compilation/warmup steps
    warmup_skip = min(args.bench_warmup_steps, max(0, len(step_records) - 1))
    steady = step_records[warmup_skip:]
    steady_step_s = float(np.median([r["step_s"] for r in steady]))
    steady_mean_s = float(np.mean([r["step_s"] for r in steady]))
    steady_fb_s = float(np.median([r["fwd_bwd_s"] for r in steady]))
    steady_opt_s = float(np.median([r["opt_s"] for r in steady]))
    steady_data_s = float(np.median([r["data_s"] for r in steady]))
    steady_samples_per_s = args.global_batch_size / steady_step_s if steady_step_s > 0 else 0.0
    total_wall_s = time.perf_counter() - t_start_total

    hw_info: dict[str, Any] = {
        "backend": args.backend,
        "hostname": platform.node(),
        "torch_version": torch.__version__,
    }
    if device.type == "cuda":
        hw_info["device_name"] = torch.cuda.get_device_name(device)
        hw_info["peak_mem_allocated_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
        hw_info["peak_mem_reserved_gib"] = round(torch.cuda.max_memory_reserved(device) / 2**30, 3)
    elif device.type == "tpu":
        hw_info["device_name"] = os.environ.get("TPU_NAME_LABEL", "Cloud TPU v6e-1")
        try:
            import torch_tpu

            hw_info["torch_tpu_version"] = getattr(torch_tpu, "__version__", "unknown")
            tpu_mod = getattr(torch_tpu, "tpu", torch_tpu)
            if hasattr(tpu_mod, "max_memory_allocated"):
                hw_info["peak_mem_allocated_gib"] = round(tpu_mod.max_memory_allocated() / 2**30, 3)
            if hasattr(tpu_mod, "max_memory_reserved"):
                hw_info["peak_mem_reserved_gib"] = round(tpu_mod.max_memory_reserved() / 2**30, 3)
        except Exception:
            pass

    result = {
        "run_name": args.run_name,
        "model": PINNED_MODEL_REPO,
        "model_revision": PINNED_MODEL_REV,
        "hardware": hw_info,
        "config": {
            "backend": args.backend,
            "mode": args.mode,
            "optimizer": args.optimizer,
            "grad_ckpt": args.grad_ckpt,
            "compile": args.compile,
            "micro_batch_size": args.micro_batch_size,
            "grad_accum": grad_accum,
            "global_batch_size": args.global_batch_size,
            "steps": args.steps,
            "bench_warmup_steps": warmup_skip,
            "pad_to_len": args.pad_to_len if args.mode == "dense" else None,
            "prebatch": args.prebatch,
            "full_history_only": args.full_history_only,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "num_episodes": args.num_episodes,
            "rows_per_episode": args.rows_per_episode,
            "dataset_samples": len(dataset),
            "trainable_params": trainable_params,
            "total_params": total_params,
            "frozen_tensors": len(frozen),
            "seq_lens_seen": sorted(seq_lens_seen),
            "vis_patches_seen": sorted(vis_patches_seen),
        },
        "summary": {
            "model_load_s": round(load_s, 2),
            "first_step_s": step_records[0]["step_s"] if step_records else 0.0,
            "steady_median_step_s": round(steady_step_s, 4),
            "steady_mean_step_s": round(steady_mean_s, 4),
            "steady_fwd_bwd_s": round(steady_fb_s, 4),
            "steady_opt_s": round(steady_opt_s, 4),
            "steady_data_s": round(steady_data_s, 4),
            "steady_samples_per_s": round(steady_samples_per_s, 4),
            "steady_ms_per_sample": round(1000.0 / max(steady_samples_per_s, 1e-6), 2),
            "initial_loss": step_records[0]["loss"] if step_records else None,
            "final_loss": step_records[-1]["loss"] if step_records else None,
            "total_wall_s": round(total_wall_s, 2),
        },
        "steps": step_records,
    }

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Wrote {out_path}", flush=True)

    del model, opt, prebatched, loader, loader_iter
    import gc

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark Alpamayo 2 Edge Robotics SFT on H100 or TPU v6e")
    p.add_argument("--run-name", required=True)
    p.add_argument("--backend", choices=["cuda", "tpu", "cpu"], required=True)
    p.add_argument("--mode", choices=["dense", "packed_flash"], default="dense")
    p.add_argument("--optimizer", choices=["device_adamw", "host_adamw"], default="host_adamw")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--data-dir", default="/tmp/a2e_synth_data")
    p.add_argument("--num-episodes", type=int, default=32)
    p.add_argument("--rows-per-episode", type=int, default=24)
    p.add_argument("--full-history-only", action="store_true", default=True)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--global-batch-size", type=int, default=16)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--bench-warmup-steps", type=int, default=2)
    p.add_argument("--pad-to-len", type=int, default=1408)
    p.add_argument("--prebatch", action="store_true")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1.0e-5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=2)
    p.add_argument("--lr-schedule-steps", type=int, default=12000)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--out-json", default=None)
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
