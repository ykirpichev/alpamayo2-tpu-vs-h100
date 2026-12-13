"""Unified 6-camera Autonomous Driving (AV) SFT benchmark trainer for nvidia/Alpamayo2-Edge.

Implements identical joint VLM + detached-KV trajectory-expert SFT hyperparameters to
NVlabs/alpamayo-recipes/recipes/alpamayo2edge_sft/configs/sft_base.yaml:
- Model: nvidia/Alpamayo2-Edge (pinned rev b92b6aa326bd3e2235db28f248ad5a30b5890e64)
- Native 6-camera, 22-frame driving input (2,892 visual tokens, 11,568 raw patches/sample)
- Joint objective: VLM CE (future_traj=1.0, CoC text=0.2, mean over supervised tokens)
  + detached-KV trajectory expert Flow Matching MSE on (64, 2) unicycle (accel, curvature)
- Per-module LR multipliers: LM 1.0x (3.5e-6), visual/projector 0.1x (3.5e-7), expert 4.0x (1.4e-5)
- Weight decay 0.1 on all trainable parameters, AdamW betas=(0.9, 0.95), eps=1e-8, max_grad_norm=1.0
- BF16 forward/backward compute with FP32 master weights and FP32 loss/constants

Supports three forward modes:
- `dense`:    Static-shape dense SDPA with vision+LLM+expert gradient checkpointing & torch.compile
              (works identically on Cloud TPU v6e and Modal H100 80GB)
- `hf_flash`: Official NVlabs native HF joint forward with FlashAttention-2 (H100 baseline)
- `hf_sdpa`:  Official NVlabs native HF joint forward with SDPA (parity / reference baseline)
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from a2e_bench.av import PINNED_AV_MODEL_REPO, PINNED_AV_MODEL_REV
from a2e_bench.av.dataset import (
    DEFAULT_FRAME_HEIGHT,
    DEFAULT_FRAME_WIDTH,
    DEFAULT_SUP_TAIL,
    FRAMES_PER_SAMPLE,
    FUTURE_STEPS,
    IGNORE_INDEX,
    NUM_CAMERAS,
    AV6CamSampleDataset,
    FixedShapeAVCollator,
    expected_visual_tokens_per_sample,
    future_traj_loss_mask,
    generate_av_dataset,
)
from a2e_bench.av.dense_forward import (
    _run_av_backbone_and_expert,
    dense_av_joint_loss,
    draw_av_flow,
    install_action_in_proj_dtype_bridge,
    restore_av_fp32_buffers,
)
from a2e_bench.trainer import (
    LR_MULTIPLIERS,
    DeviceMasterAdamW,
    HostMasterAdamW,
    build_param_groups,
    enable_vision_grad_ckpt,
    move_batch_to_device,
    resolve_device,
    sync_device,
    warmup_cosine_factor,
)

AV_TASK_NAME = "av_6cam"
OFFICIAL_AV_GBS = 64


@contextlib.contextmanager
def _noncausal_expert_mask(config: Any, enabled: bool = True):
    """Instance-local noncausal mask toggle matching recipes/alpamayo2edge_sft/models/expert_masking.py."""
    if not enabled:
        yield
        return
    missing = object()
    prev = vars(config).get("is_causal", missing)
    config.is_causal = False
    try:
        yield
    finally:
        if prev is missing:
            del config.is_causal
        else:
            config.is_causal = prev


def hf_av_joint_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    flow_time: torch.Tensor | None = None,
    noise: torch.Tensor | None = None,
    flow_generator: torch.Generator | None = None,
    loss_w_others: float = 1.0,
    loss_w_future_traj: float = 1.0,
    traj_token_weight: float = 1.0,
    text_token_weight: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Official NVlabs native HF joint forward pass (verbatim Alpamayo2EdgeSFTMixin._forward_joint math)."""
    from transformers.cache_utils import DynamicCache

    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    valid = attention_mask.bool()
    labels_mask = batch["labels_mask"]
    anchor_columns = batch["anchor_columns"]
    target_actions = batch["target_actions"].float()
    device = input_ids.device
    bsz = input_ids.shape[0]

    positions = batch.get("position_ids")
    if positions is None:
        positions, _ = model.vlm.model.get_rope_index(
            input_ids=input_ids,
            mm_token_type_ids=batch["mm_token_type_ids"],
            image_grid_thw=batch["image_grid_thw"],
            attention_mask=valid,
        )
        if positions.ndim == 2:
            positions = positions.unsqueeze(0).expand(3, -1, -1)

    vlm_inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "mm_token_type_ids": batch["mm_token_type_ids"],
        "pixel_values": batch["pixel_values"],
        "image_grid_thw": batch["image_grid_thw"],
        "position_ids": positions,
    }

    use_autocast = device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
        outputs = model.vlm.model(**vlm_inputs, use_cache=True)

        # 1. Exact VLM CE loss
        labels = torch.where(labels_mask, input_ids, IGNORE_INDEX)
        predictor_mask = labels[:, 1:].ne(IGNORE_INDEX)
        logits = model.vlm.lm_head(outputs.last_hidden_state[:, :-1][predictor_mask])
        target_labels = labels[:, 1:][predictor_mask].contiguous()
        cap = float(getattr(model.config, "logit_cap", 0.0) or 0.0)
        if cap > 0.0:
            logits = cap * torch.tanh(logits / cap)

        traj_mask = future_traj_loss_mask(
            labels,
            model.config.traj_ids,
            model.config.future_vocab_size,
            model.config.vlm_config.text_config.eos_token_id,
        )
        target_traj_mask = traj_mask[:, 1:][predictor_mask].contiguous()
        token_losses = F.cross_entropy(logits.float(), target_labels, reduction="none")
        token_losses = token_losses * torch.where(target_traj_mask, traj_token_weight, text_token_weight)
        vlm_ce = token_losses.mean() * loss_w_others

        # 2. Detached KV cache cropped to max anchor column + 1
        cache_length = int(anchor_columns.max().item()) + 1
        expert_cache = DynamicCache(
            [
                (
                    layer.keys[..., :cache_length, :].detach(),
                    layer.values[..., :cache_length, :].detach(),
                )
                for layer in outputs.past_key_values.layers
            ]
        )
        visible = valid[:, :cache_length] & (
            torch.arange(cache_length, device=device)[None, :] <= anchor_columns[:, None]
        )
        rows = torch.arange(bsz, device=device)
        expert_start = positions[:, rows, anchor_columns].amax(dim=0) + 1

        # 3. Trajectory Expert Flow Matching
        diffusion_cfg = getattr(getattr(model.config, "expert_config", None), "diffusion_cfg", None) or {}
        sampler = diffusion_cfg.get("train_timestep_sampler", "beta")
        if flow_time is None or noise is None:
            flow_time, noise = draw_av_flow(target_actions, generator=flow_generator, sampler=sampler)
        flow_time = flow_time.float()
        noise = noise.float()
        noisy_x = flow_time * target_actions + (1.0 - flow_time) * noise

        install_action_in_proj_dtype_bridge(model.expert.action_in_proj)
        expert_embeds = model.expert.action_in_proj(noisy_x, flow_time)
        horizon = expert_embeds.shape[1]
        exp_pos = torch.arange(horizon, device=device).view(1, 1, -1).expand(3, bsz, -1).clone()
        exp_pos += expert_start[:, None]

        expert_token_mask = visible.new_ones((bsz, horizon))
        exp_attn_mask = torch.cat([visible, expert_token_mask], dim=1).to(attention_mask.dtype)
        noncausal = bool(getattr(model.expert.config, "expert_non_causal_attention", True))
        fwd_kwargs = {"is_causal": False} if noncausal else {}
        with _noncausal_expert_mask(model.expert.expert.config, enabled=noncausal):
            exp_out = model.expert.expert(
                inputs_embeds=expert_embeds,
                position_ids=exp_pos,
                past_key_values=expert_cache,
                attention_mask=exp_attn_mask,
                use_cache=True,
                **fwd_kwargs,
            )
        pred = model.expert.action_out_proj(exp_out.last_hidden_state).view(bsz, *target_actions.shape[1:])
        expert_loss = F.mse_loss(target_actions - noise, pred.float()) * loss_w_future_traj

    total_loss = vlm_ce + expert_loss
    return total_loss, vlm_ce.detach(), expert_loss.detach()


def run_av_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = resolve_device(args.backend)
    t_start_total = time.perf_counter()

    # 1. Load released nvidia/Alpamayo2-Edge checkpoint in BF16
    from alpamayo2_edge.models.alpamayo2_edge import Alpamayo2Edge

    attn_impl = "flash_attention_2" if args.mode == "hf_flash" else "sdpa"
    t_load0 = time.perf_counter()
    model = Alpamayo2Edge.from_pretrained(
        args.model_dir,
        dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        local_files_only=os.path.isdir(args.model_dir),
    )
    model.to(device=device, dtype=torch.bfloat16)
    restore_av_fp32_buffers(model)
    install_action_in_proj_dtype_bridge(model.expert.action_in_proj)
    model.requires_grad_(True)
    model.train()
    if args.grad_ckpt:
        if args.mode != "dense":
            print(
                "WARN: Native HF joint mode cannot checkpoint LLM KV cache; enabling vision-only grad ckpt.",
                flush=True,
            )
        n_vis_gc = enable_vision_grad_ckpt(model)
        print(f"Vision gradient checkpointing enabled (modules={n_vis_gc})", flush=True)
    load_s = time.perf_counter() - t_load0

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    frozen_tensors = sum(1 for p in model.parameters() if not p.requires_grad)

    # 2. Generate deterministic 6-camera AV dataset matching checkpoint history horizon
    history_tokens = int(model.config.tokens_per_history_traj)
    num_history_steps = history_tokens // 3 + 1
    data_dir = generate_av_dataset(
        args.data_dir,
        num_clips=args.num_clips,
        seed=args.seed,
        num_history_steps=num_history_steps,
        num_future_steps=FUTURE_STEPS,
        width=args.frame_width,
        height=args.frame_height,
    )
    dataset = AV6CamSampleDataset(data_dir)
    vis_tokens_est, vis_patches_est = expected_visual_tokens_per_sample(
        height=args.frame_height, width=args.frame_width
    )

    # 3. Build optimizer (FP32 master weights, exact NVlabs per-module LR multipliers)
    groups = build_param_groups(
        model,
        base_lr=args.lr,
        weight_decay=args.weight_decay,
        lr_multipliers=LR_MULTIPLIERS,
    )
    if args.optimizer == "host_adamw":
        opt = HostMasterAdamW(groups, betas=(0.9, 0.95), eps=1e-8)
    else:
        opt = DeviceMasterAdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=(device.type == "cuda"))

    # 4. DataLoader with deterministic sample order & CPU-side static collation
    collator = FixedShapeAVCollator(
        model_dir=args.model_dir,
        model=model,
        pad_to_len=args.pad_to_len if args.mode == "dense" else None,
        precompute_static_indices=(args.mode == "dense"),
        sup_tail=args.sup_tail,
        include_nav=True,
        include_cot=(not args.trajectory_only),
    )

    if args.global_batch_size % args.micro_batch_size != 0:
        raise ValueError("global_batch_size must be divisible by micro_batch_size")
    grad_accum = args.global_batch_size // args.micro_batch_size

    gen = torch.Generator().manual_seed(args.seed)
    sampler = torch.utils.data.RandomSampler(
        dataset,
        replacement=True,
        num_samples=args.steps * args.global_batch_size,
        generator=gen,
    )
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
    flow_gen = torch.Generator().manual_seed(args.seed + 1000)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    prebatched: list[dict[str, torch.Tensor]] | None = None
    if args.prebatch:
        t_pb = time.perf_counter()
        prebatched = [next(loader_iter) for _ in range(args.steps * grad_accum)]
        print(f"Pre-collated {len(prebatched)} AV micro-batches in {time.perf_counter() - t_pb:.2f}s", flush=True)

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
        core_fn = torch.compile(_run_av_backbone_and_expert, backend=compile_backend, dynamic=False)

    print(
        f"Starting AV 6-cam run '{args.run_name}': backend={args.backend} mode={args.mode} "
        f"opt={args.optimizer} grad_ckpt={args.grad_ckpt} compile={args.compile} "
        f"mb={args.micro_batch_size} accum={grad_accum} gbs={args.global_batch_size} "
        f"pad={args.pad_to_len if args.mode == 'dense' else 'dyn'} steps={args.steps} "
        f"trainable={trainable_params/1e9:.3f}B/{total_params/1e9:.3f}B "
        f"cams={NUM_CAMERAS} frames={FRAMES_PER_SAMPLE} est_vis_tok={vis_tokens_est}",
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
        vlm_ce_accum: torch.Tensor | None = None
        exp_loss_accum: torch.Tensor | None = None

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
                loss, vlm_ce, exp_loss = dense_av_joint_loss(
                    model,
                    batch,
                    grad_ckpt=args.grad_ckpt,
                    flow_generator=flow_gen,
                    core_fn=core_fn,
                )
            else:
                loss, vlm_ce, exp_loss = hf_av_joint_loss(
                    model,
                    batch,
                    flow_generator=flow_gen,
                )
            scaled_loss = loss / grad_accum
            scaled_loss.backward()
            sync_device(device)
            t_fwdbwd_acc += time.perf_counter() - t_fb0

            loss_accum = loss.detach() if loss_accum is None else (loss_accum + loss.detach())
            vlm_ce_accum = vlm_ce if vlm_ce_accum is None else (vlm_ce_accum + vlm_ce)
            exp_loss_accum = exp_loss if exp_loss_accum is None else (exp_loss_accum + exp_loss)

        loss_val = float(loss_accum.cpu()) / grad_accum if loss_accum is not None else 0.0
        vlm_ce_val = float(vlm_ce_accum.cpu()) / grad_accum if vlm_ce_accum is not None else 0.0
        exp_loss_val = float(exp_loss_accum.cpu()) / grad_accum if exp_loss_accum is not None else 0.0

        t_opt0 = time.perf_counter()
        grad_norm = opt.step(max_grad_norm=1.0)
        sync_device(device)
        t_opt = time.perf_counter() - t_opt0
        t_step = time.perf_counter() - t_step0

        rec = {
            "step": step,
            "loss": round(loss_val, 6),
            "vlm_ce": round(vlm_ce_val, 6),
            "expert_loss": round(exp_loss_val, 6),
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
            f"step {step:02d}/{args.steps} | loss={rec['loss']:.4f} "
            f"(vlm={rec['vlm_ce']:.4f} exp={rec['expert_loss']:.4f}) gn={rec['grad_norm']:.3f} "
            f"step={rec['step_s']:.2f}s (fb={rec['fwd_bwd_s']:.2f}s opt={rec['opt_s']:.2f}s data={rec['data_s']:.2f}s) "
            f"thru={rec['samples_per_s']:.3f} samp/s",
            flush=True,
        )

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
        "task": AV_TASK_NAME,
        "run_name": args.run_name,
        "model": PINNED_AV_MODEL_REPO,
        "model_revision": PINNED_AV_MODEL_REV,
        "hardware": hw_info,
        "config": {
            "task": AV_TASK_NAME,
            "av_prompt_format": "trajectory" if args.trajectory_only else "nav_cot",
            "num_cameras": NUM_CAMERAS,
            "frames_per_sample": FRAMES_PER_SAMPLE,
            "visual_tokens_per_sample": vis_tokens_est,
            "visual_patches_per_sample": vis_patches_est,
            "official_gbs": OFFICIAL_AV_GBS,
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
            "sup_tail": args.sup_tail if args.mode == "dense" else None,
            "prebatch": args.prebatch,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "num_clips": args.num_clips,
            "dataset_samples": len(dataset),
            "trainable_params": trainable_params,
            "total_params": total_params,
            "frozen_tensors": frozen_tensors,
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
            "initial_vlm_ce": step_records[0]["vlm_ce"] if step_records else None,
            "final_vlm_ce": step_records[-1]["vlm_ce"] if step_records else None,
            "initial_expert_loss": step_records[0]["expert_loss"] if step_records else None,
            "final_expert_loss": step_records[-1]["expert_loss"] if step_records else None,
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
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark 6-camera Alpamayo 2 Edge AV SFT on H100 or TPU v6e")
    p.add_argument("--run-name", required=True)
    p.add_argument("--backend", choices=["cuda", "tpu", "cpu"], required=True)
    p.add_argument("--mode", choices=["dense", "hf_flash", "hf_sdpa"], default="dense")
    p.add_argument("--optimizer", choices=["device_adamw", "host_adamw"], default="host_adamw")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--data-dir", default="/tmp/a2e_av6cam_data")
    p.add_argument("--num-clips", type=int, default=32)
    p.add_argument("--frame-width", type=int, default=DEFAULT_FRAME_WIDTH)
    p.add_argument("--frame-height", type=int, default=DEFAULT_FRAME_HEIGHT)
    p.add_argument("--trajectory-only", action="store_true")
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--global-batch-size", type=int, default=16)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--bench-warmup-steps", type=int, default=2)
    p.add_argument("--pad-to-len", type=int, default=3584)
    p.add_argument("--sup-tail", type=int, default=DEFAULT_SUP_TAIL)
    p.add_argument("--prebatch", action="store_true")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=3.5e-6)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=2)
    p.add_argument("--lr-schedule-steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--out-json", default=None)
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    run_av_benchmark(args)


if __name__ == "__main__":
    main()
