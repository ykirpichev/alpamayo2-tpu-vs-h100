# Alpamayo 2 Edge for Robotics (2.6B VLA): Cloud TPU v6e vs Modal H100 Finetuning & Cost Study

A TPU Builders study comparing supervised fine-tuning (SFT) of NVIDIA's **`nvidia/Alpamayo2-Edge-Robotics`** (2.6B Vision-Language-Action model: Cosmos 3 Edge backbone + SigLIP2 vision encoder + flow-matching waypoint action expert) on **Google Cloud TPU v6e (TorchTPU)** vs **NVIDIA H100 (Modal)**.

## Experimental Design

- **Model**: `nvidia/Alpamayo2-Edge-Robotics` (revision `633166207f038c0f2f986b98bb2237e081f07c0d`, 2.6B params, 16 unreached parameters frozen per `NVlabs/alpamayo-recipes`).
- **Objective & Hyperparameters**: Identical to `NVlabs/alpamayo-recipes/recipes/alpamayo2edge_robotics_sft/configs/sft_indoor.yaml` — flow-matching MSE loss in FP32, BF16 forward/backward compute, FP32 master weights + AdamW (`betas=(0.9, 0.95)`, `weight_decay=0.1`, `max_grad_norm=1.0`, per-module LRs: LM `1e-5`, visual/projector `1e-6`, expert `4e-5`).
- **Dataset**: Deterministic procedural 1280×720 indoor corridor navigation episodes matching the Unitree G1 camera resolution and 8-frame history visual token budget (~1,900 tokens/sample), zero gated dependencies.
- **Static-Shape Dense Forward for TPU**: Replaces boolean-indexed token packing (`embeds[valid]`, `int(cu_seqlens[...])`) with mathematically equivalent fixed-shape `(B, 2048)` batched SDPA and static `index_copy` image token insertion (verified numerically against NVIDIA's packed forward pass on H100).
- **Memory Strategy on TPU v6e-1 (32 GB HBM)**: Uses `HostMasterAdamW` (FP32 master weights & AdamW moments in host RAM, BF16 weights & gradients on TPU) + backbone gradient checkpointing so the full 2.6B VLA fine-tunes on a single TPU v6e chip.

## Reproduce

```bash
# 1. Modal H100 baseline (dense SDPA parity + official packed FlashAttention-2)
modal run scripts/modal_train.py --suite all

# 2. GCP Cloud TPU v6e-1 (project: tpu-builders-509006, Spot with auto-delete trap)
ALLOW_CREATE=1 bash scripts/tpu_run.sh

# 3. Generate cost & loss comparison report + charts
PYTHONPATH=src python3 -m a2e_bench.analyze --results-dir results
```

## Results

_Benchmark runs in progress — results will be populated in `results/report.md` and below._
