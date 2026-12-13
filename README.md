# Alpamayo 2 Edge (2.6B VLA): Cloud TPU v6e-1 vs Modal H100 80GB — Quality & Performance Study

**[Interactive Report Page (GitHub Pages)](https://ykirpichev.github.io/alpamayo2-tpu-vs-h100/)** · **[Full Generated Report](results/report.md)**

A reproducible benchmark comparing supervised fine-tuning (SFT) **training quality, numerical parity, throughput, latency breakdown, compilation, and memory scaling** of NVIDIA's **Alpamayo 2 Edge** Vision-Language-Action (VLA) models on **Google Cloud TPU v6e-1 (`TorchTPU`)** vs **strict NVIDIA H100 80GB HBM3 (Modal)** across two regimes:

1. **1-Camera Robotics (`nvidia/Alpamayo2-Edge-Robotics`, 2.634B)**: 1 camera × 8 frames (`1,233` visual tokens / `4,932` raw patches, `L=1,408`), flow-matching waypoint SFT (`sft_indoor.yaml`, official `GBS=1024`).
2. **6-Camera Autonomous Driving (`nvidia/Alpamayo2-Edge`, 2.651B)**: 6 surround cameras × 22 RGB frames (`2,892` visual tokens / `11,568` raw patches, `L=3,584`), joint VLM CoC/trajectory CE + detached-KV diffusion trajectory expert SFT (`sft_base.yaml`, official `GBS=64`).

> **Headline Findings (17 Verified Runs: 7 TPU v6e-1 + 7 Strict H100 80GB + 3 Modal H200):**
> - **Exact Training Quality & Numerical Parity**: Both 2.6B VLAs fine-tune end-to-end on a single 32 GB Cloud TPU v6e-1 (`ct6e-standard-1t`) with BF16 compute and FP32 master weights, matching strict H100 loss trajectories step-for-step:
>   - **6-Cam AV (`GBS=64`)**: Compiled TPU v6e-1 `1.3861 → 1.3095` vs strict H100 `hf_flash` `1.3870 → 1.3094` (**`final_diff=0.000135`**, `max_abs=0.000914`; VLM CE diff `0.000671`, Expert FM diff `0.000806`). Forward parity on H100: `abs_diff=0.000585`.
>   - **1-Cam Robotics (`GBS=64`)**: Eager TPU v6e-1 `1.2572 → 0.5664` vs strict H100 `packed_flash` `1.2642 → 0.5657` (**`final_diff=0.0007`**, `max_abs=0.0070`). Forward parity on H100: `abs_diff=0.001000`.
> - **Multi-Camera Scaling Narrows the Per-Chip Throughput Gap (`0.16× → 0.30×` Raw)**: Moving from 1-Cam Robotics to 6-Cam AV (`2.35×` visual patches, `2.55×` sequence length) forces even 80 GB H100 down to `MB=1` (`65.1–70.3 GiB` reserved), dropping H100 throughput **`3.56×`** at `GBS=64` (`10.24 → 2.87 samp/s`; `2.91 samp/s` peak at `GBS=16`). On TPU v6e-1, direct `GBS=64` throughput drops only **`1.92×`** (`1.67 → 0.87 samp/s`) because heavier `L=3,584` compute saturates the v6e MXU and shrinks `HostMasterAdamW` overhead from `50.4%` (`GBS=16` Robotics) down to **`8.3%`** (`GBS=64` 6-Cam AV).
> - **XLA Compilation & Memory Engineering**: `torch.compile(backend="tpu", dynamic=False)` speeds up TPU fwd+bwd by **`+32.7%`** on 6-Cam AV (`22.60s → 17.04s`, `+22.6%` end-to-end, `420 → 219` compilations) and **`+12.9%`** on 1-Cam Robotics (`7.38s → 6.54s`, `427–432 → 165` compilations). Dual Vision+LLM+Expert gradient checkpointing + flat-packed `HostMasterAdamW` fit both 2.6B models cleanly inside 32 GB HBM.

---

## Input & Output Examples

Concrete samples rendered directly from our deterministic datasets (`a2e_bench.dataset` and `a2e_bench.av.dataset`, `seed=43`):

### 1-Camera Robotics (`nvidia/Alpamayo2-Edge-Robotics`, Episode `synth_0001`)
- **Input**: Instruction `"Turn gently left toward the blue pillar and stop."` + 8 RGB front-camera frames (`1280×720`, `t-7 → t0`) → `1,233` visual tokens (`4,932` raw patches), fixed static length `L=1,408`.
- **Target Output**: 8 ego-frame waypoints `[forward_m, left_m, yaw_rad]` (`k=1: [0.1927, 0.0000, +0.0647]`, `k=4: [0.7654, +0.0745, +0.2587]`, `k=8: [1.4862, +0.3423, +0.5174]`, `+29.6°` left; stop-frame `row=23` all zeros, 5× oversampled) supervised via FP32 Flow-Matching MSE.

![1-Camera Robotics Input & Output Example](results/example_robotics_io.png)

### 6-Camera Autonomous Driving (`nvidia/Alpamayo2-Edge`, Clip `av6cam_0001`)
- **Input**: Navigation `"Turn left in 15m"` + 20-step ego history (`-1.9s → 0.0s`, 57 discrete tokens) + 6 surround cameras / 22 RGB frames (2 front × 5 frames @ `320×576` + 4 side/rear × 3 frames @ `224×416`) → `2,892` visual tokens (`11,568` patches, `2.35×` Robotics), static `L=3,584`.
- **Dual-Head Target Output**:
  - **VLM CE head (`sup_tail=256`)**: Chain-of-Causation text (`w=0.2`): `"The left-turn signal is green and oncoming traffic is clear, so decelerate smoothly and turn left."` + `128` discrete future trajectory tokens (`w=1.0`).
  - **Action Expert FM head**: continuous `(64, 2)` unicycle controls over `+0.1s → +6.4s` @ 10 Hz (`speed 7.71 → 6.07 m/s`, `mean accel -0.261 m/s²`, `curvature 0.000 → +0.029 m⁻¹`, endpoint `36.84 m` fwd / `+19.12 m` left / `+63.3°`).

![6-Camera AV Input & Output Example](results/example_av6cam_io.png)

---

## Cross-Task Scaling Summary: 1-Camera Robotics vs 6-Camera AV

| Task | Platform & Mode | Best Run (Raw / Official-GBS) | Seq Len | Vis Tokens / Patches | Raw samp/s | Latency (ms/samp) | Opt % | Official-GBS samp/s | TPU / H100 Ratio |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **1-Cam Robotics** | Cloud TPU v6e-1 (`dense`) | `mb4_gc_gbs64` / `mb2_gc_compile_gbs16` | 1,408 | 1,233 / 4,932 | **1.67** | 597.1 | 15.9% | **2.38** | **0.16× raw · 0.23× proj** |
| **1-Cam Robotics** | Strict H100 80GB (`dense` SDPA) | `h100_80g_dense_sdpa_pad1408_mb4_gbs16` | 1,408 | 1,233 / 4,932 | 8.59 | 116.4 | 3.4% | 8.89 | same-algo ref |
| **1-Cam Robotics** | Strict H100 80GB (`packed_flash`) | `packed_flash_mb4_gbs64` / `..._gbs16` | 1,395 | 1,233 / 4,932 | **10.24** | 97.7 | 1.0% | **10.46** | 1.00× baseline |
| **6-Cam AV** | Cloud TPU v6e-1 (`dense` compile) | `av6cam_dense_mb1_gc_compile_gbs64` | 3,584 | 2,892 / 11,568 | **0.87** | 1,146.4 | **8.3%** | **0.87** | **0.30× raw · 0.30× GBS=64** |
| **6-Cam AV** | Strict H100 80GB (`dense` SDPA) | `av6cam_dense_sdpa_pad3584_mb1_gbs16` | 3,584 | 2,892 / 11,568 | 2.60 | 384.6 | 1.2% | 2.62 | same-algo ref |
| **6-Cam AV** | Strict H100 80GB (`hf_flash`) | `av6cam_hf_flash_mb1_gbs16` / `..._gbs64` | 3,415 | 2,892 / 11,568 | **2.91** | 344.0 | 1.3% | **2.93** | 1.00× baseline |

*Official recipe GBS: `1024` for 1-Cam Robotics (`sft_indoor.yaml`), `64` for 6-Cam AV (`sft_base.yaml`). For 6-Cam AV on TPU v6e-1, `0.87 samp/s` (`0.8723`) is directly measured at `GBS=64` with zero extrapolation; direct `GBS=64` H100 (`h100_80g_av6cam_hf_flash_mb1_gbs64`) measured `2.8707 samp/s` (`348.35 ms/sample`), giving a direct `GBS=64` speed ratio of `0.304×`.*

![Performance & Latency Scaling: 1-Camera Robotics vs 6-Camera AV](results/robotics_vs_av_comparison.png)

---

## Hardware Transparency Note (`H100` vs `H200` on Modal)

Modal's default `gpu="H100"` transparently served **`NVIDIA H200`** (141 GB HBM3e). To guarantee zero misrepresentation:

- All primary GPU benchmarks (both 1-Cam Robotics and 6-Cam AV) use **strict `gpu="H100!"`** verified as `NVIDIA H100 80GB HBM3` (`results/h100_80g_*.json`).
- Modal's auto-upgraded `NVIDIA H200` runs (`results/h100_*.json`) are tracked in a **completely separate bucket** (`Modal H200`). On compute-bound 1-Cam Robotics `packed_flash`, throughput is virtually identical (`10.06 samp/s` on strict H100 80GB vs `10.10 samp/s` on H200 at `MB=4, GBS=16`), while H200's extra HBM allows `MB=8, pad=2048` (`83.8 GiB` peak reserved) which would OOM on 80 GB H100.

---

## Experimental Design, Numerical Parity & TPU Engineering

### Models & Objectives
- **1-Camera Robotics (`nvidia/Alpamayo2-Edge-Robotics`, rev `633166207f038c0f2f986b98bb2237e081f07c0d`)**: `2,319,523,059` trainable / `2,634,369,779` total params (`16` unreached tensors frozen per `NVlabs/alpamayo-recipes`). Flow-matching MSE loss in FP32, BF16 compute, FP32 master weights + AdamW (`betas=(0.9, 0.95)`, `wd=0.1`, `max_grad_norm=1.0`, per-module LRs: LM `1e-5`, visual/projector `1e-6`, expert `4e-5`). Procedural `1280×720` indoor corridor episodes matching Unitree G1's 8-frame history (`1,233` visual tokens / `4,932` patches, `~1,392–1,395` tokens/sample).
- **6-Camera AV (`nvidia/Alpamayo2-Edge`, rev `b92b6aa326bd3e2235db28f248ad5a30b5890e64`, `gated: False`)**: `2,651,163,378 / 2,651,163,378` trainable params (`0` frozen). Matches `configs/sft_base.yaml` (`nav_cot` native task): 4 side/rear cameras (`cross_left_120`, `cross_right_120`, `rear_left_70`, `rear_right_70`) × 3 frames (`224×416`) + 2 front cameras (`front_wide_120`, `front_tele_30`) × 5 frames (`320×576`) = **22 RGB frames, `2,892` visual tokens (`11,568` patches), `3,411–3,415` tokens/sample (`pad=3584`)**. Joint VLM CE loss (future traj token weight `1.0`, CoC text `0.2`) + detached-KV trajectory expert flow-matching MSE on `(64, 2)` unicycle `(accel, curvature)`.

### Static-Shape Dense Forward Parity (Verified on Strict H100 80GB)
- **1-Cam Robotics (`src/a2e_bench/dense_forward.py`)**: Replaces boolean-indexed token packing with fixed-shape `(B, 1408)` batched SDPA and static `index_copy` image insertion.
  - Strict H100 80GB (`pad=1408`): `dense_loss=0.011739` vs `packed_loss=0.010739` (**`abs_diff=0.001000`**).
  - Modal H200 (`pad=2048`): `dense_loss=0.032840` vs `packed_loss=0.034889` (**`abs_diff=0.002049`**).
- **6-Cam AV (`src/a2e_bench/av/dense_forward.py`)**: Checkpoints SigLIP2 ViT + all 28 LLM layers + trajectory expert while exporting detached `(k, v)` caches (official `Alpamayo2EdgeSFTMixin` forbids gradient checkpointing in joint mode), slices `lm_head` only on the static right tail (`sup_tail=256`, saving 3.4 GiB even on H100), and uses XLA-native `log_softmax + gather` CE and `position_ids.gather`.
  - Strict H100 80GB (`pad=3584`): `dense_loss=1.266458` vs `hf_loss=1.265873` (**`abs_diff=0.000585`**, `vlm_ce_diff=0.000373`, `expert_diff=0.000212`).

### Cloud TPU v6e-1 (`TorchTPU`) Engineering Lessons
- **Container & Hardware**: `vllm/vllm-torchtpu:v0.32.0` (`torch 2.13.0+cpu`, `libtpu 0.0.50`) on GCP `ct6e-standard-1t` (`32 GB` HBM).
- **Missing TPU Op Bridges**:
  - `F.interpolate(..., antialias=True)` lacks `aten::_upsample_bilinear2d_aa.out` on TorchTPU and lacks a CPU BF16 kernel → bridged cleanly via CPU FP32 for the ~3 MB ViT positional embedding table.
  - `torch.logspace` in `Alpamayo2-Edge` action-space buffer init lacks `aten::logspace.out` on TPU → initialized in CPU FP32 before `.to(tpu)`.
- **Dual Vision + LLM Gradient Checkpointing**: Without checkpointing the 27-layer SigLIP2 ViT (`vlm.model.visual`), Robotics `mb4_gc` missed 32 GB HBM by just `7 MB`. Enabling vision+LLM checkpointing unlocked Robotics `MB=4` eager and `MB=2` `torch.compile(backend="tpu")` (`num_compilations=165` vs `427–432` eager) AND unlocked 6-Cam AV `MB=1` compiled (`num_compilations=219–227` vs `420` eager, `99.9%` cache hits, `+32.7%` fwd+bwd speedup).
- **Flat-Packed `HostMasterAdamW`**: Packing the 3 LR parameter groups into contiguous CPU FP32 buffers with chunked BF16 PCIe transfers and `foreach=False` cut host optimizer time from `7.49s` down to `5.34–6.65s/step` (`d2h ~1.6–2.2s`, `adam ~2.2–2.4s`, `h2d ~1.3–1.9s`).
- **32 GB HBM Boundaries**:
  - 1-Cam Robotics: `mb4_gc_compile` compiled cleanly (`num_compilations=196`) but failed at executable load (`8.78 GiB` contiguous reservation requested vs `1.41 GiB` reservable); `mb8_gc` OOM'd (`324.69 MiB` requested, `71.61 MiB` free).
  - 6-Cam AV: `mb1_gc_compile` fits comfortably on a single 32 GB chip (no `v6e-4` required); `mb2_gc` (`23,136` patches, `2×3584` tokens) missed 32 GB HBM by just `17.5 MiB` (`190.19 MiB` requested, `172.69 MiB` free).

---

## Task 1: 1-Camera Robotics (`Alpamayo2-Edge-Robotics`)

| Run | Platform Group | Mode & Flags | Opt | MB / GBS | 1st Step (s) | Steady Step (s) | Fwd+Bwd (s) | Opt (s) | Opt % | Raw Measured samp/s | Projected GBS=1024 samp/s | Loss (start → end) | Peak Mem (GiB) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `tpu_v6e1_dense_mb2_gc_compile_gbs16` | Cloud TPU v6e-1 | `dense` (`pad=1408, gc, compile`) | `host_adamw` | 2 / 16 | 110.56 | 11.83 | 6.54 | 5.34 | 45.1% | **1.35** | **2.38** | 0.9707 → 0.3215 | - |
| `tpu_v6e1_dense_mb2_gc_gbs16` | Cloud TPU v6e-1 | `dense` (`pad=1408, gc`) | `host_adamw` | 2 / 16 | 30.69 | 14.85 | 7.38 | 7.49 | 50.4% | **1.08** | **2.10** | 1.0460 → 0.3391 | - |
| `tpu_v6e1_dense_mb4_gc_gbs16` | Cloud TPU v6e-1 | `dense` (`pad=1408, gc`) | `host_adamw` | 4 / 16 | 73.96 | 14.33 | 7.90 | 6.34 | 44.3% | **1.12** | **1.98** | 1.0500 → 0.3567 | - |
| `tpu_v6e1_dense_mb4_gc_gbs64` | Cloud TPU v6e-1 | `dense` (`pad=1408, gc`) | `host_adamw` | 4 / 64 | 65.67 | 38.22 | 31.95 | 6.08 | 15.9% | **1.67** | **1.96** | 1.2572 → 0.5664 | - |
| `h100_80g_dense_sdpa_pad1408_mb4_gbs16` | Modal H100 80GB (strict) | `dense` (`pad=1408`) | `device_adamw` | 4 / 16 | 2.28 | 1.86 | 1.77 | 0.06 | 3.4% | **8.59** | **8.89** | 1.0615 → 0.3217 | 69.6 / 72.1 |
| `h100_80g_packed_flash_mb4_gbs16` | Modal H100 80GB (strict) | `packed_flash` | `device_adamw` | 4 / 16 | 1.86 | 1.59 | 1.50 | 0.06 | 3.9% | **10.06** | **10.46** | 1.0587 → 0.3171 | 66.1 / 72.5 |
| `h100_80g_packed_flash_mb4_gbs64` | Modal H100 80GB (strict) | `packed_flash` | `device_adamw` | 4 / 64 | 6.70 | 6.25 | 6.06 | 0.07 | 1.0% | **10.24** | **10.34** | 1.2642 → 0.5657 | 66.1 / 72.7 |
| `h100_dense_sdpa_mb4_gbs16` | Modal H200 (auto) | `dense` (`pad=2048`) | `device_adamw` | 4 / 16 | 2.90 | 2.24 | 2.14 | 0.06 | 2.6% | **7.14** | **7.33** | 1.0615 → 0.3285 | 76.5 / 79.1 |
| `h100_dense_sdpa_mb8_gc_gbs16` | Modal H200 (auto) | `dense` (`pad=2048, gc`) | `device_adamw` | 8 / 16 | 2.81 | 2.38 | 2.29 | 0.06 | 2.4% | **6.74** | **6.90** | 1.0615 → 0.3149 | 81.6 / 83.8 |
| `h100_packed_flash_mb4_gbs16` | Modal H200 (auto) | `packed_flash` | `device_adamw` | 4 / 16 | 2.62 | 1.58 | 1.49 | 0.06 | 3.6% | **10.10** | **10.46** | 1.0587 → 0.3193 | 66.1 / 72.5 |

*Empirical amortization check (`GBS=16 → 64`): TPU `mb4_gc` predicts `1.67` vs measured `1.67 samp/s` (`-0.2%` delta); Strict H100 `packed_flash` predicts `10.36` vs measured `10.24 samp/s` (`+1.2%` delta).*

![1-Camera Robotics Loss Curves](results/loss_curves.png)

---

## Task 2: 6-Camera Autonomous Driving (`Alpamayo2-Edge`)

| Run | Platform Group | Mode & Flags | Opt | MB / GBS | 1st Step (s) | Steady Step (s) | Fwd+Bwd (s) | Opt (s) | Opt % | Raw Measured samp/s | Projected GBS=64 samp/s | Loss (start → end) | Peak Mem (GiB) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64` | Cloud TPU v6e-1 | `dense` (`pad=3584, gc, compile`) | `host_adamw` | 1 / 64 | 170.96 | 73.37 | 66.51 | 6.12 | **8.3%** | **0.87** | **0.87** | 1.3861 → 1.3095 | - |
| `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs16` | Cloud TPU v6e-1 | `dense` (`pad=3584, gc, compile`) | `host_adamw` | 1 / 16 | 122.87 | 23.90 | 17.04 | 6.65 | 27.8% | **0.67** | **0.85** | 1.4300 → 1.0886 | - |
| `tpu_v6e1_av6cam_dense_mb1_gc_gbs16` | Cloud TPU v6e-1 | `dense` (`pad=3584, gc`) | `host_adamw` | 1 / 16 | 85.74 | 29.29 | 22.60 | 6.53 | 22.3% | **0.55** | **0.66** | 1.4305 → 1.0878 | - |
| `h100_80g_av6cam_hf_flash_mb1_gbs16` | Modal H100 80GB (strict) | `hf_flash` | `device_adamw` | 1 / 16 | 6.28 | 5.50 | 5.36 | 0.07 | 1.3% | **2.91** | **2.93** | 1.4316 → 1.0888 | 65.1 / 68.5 |
| `h100_80g_av6cam_hf_flash_mb1_gbs64` | Modal H100 80GB (strict) | `hf_flash` | `device_adamw` | 1 / 64 | 22.76 | 22.29 | 21.90 | 0.07 | 0.3% | **2.87** | **2.87** | 1.3870 → 1.3094 | 65.1 / 70.3 |
| `h100_80g_av6cam_dense_sdpa_pad3584_mb1_gbs16` | Modal H100 80GB (strict) | `dense` (`pad=3584`) | `device_adamw` | 1 / 16 | 6.68 | 6.15 | 5.97 | 0.07 | 1.2% | **2.60** | **2.62** | 1.4310 → 1.0853 | 61.5 / 65.2 |
| `h100_80g_av6cam_dense_sdpa_pad3584_mb2_gc_gbs16` | Modal H100 80GB (strict) | `dense` (`pad=3584, gc`) | `device_adamw` | 2 / 16 | 8.60 | 8.35 | 8.20 | 0.07 | 0.9% | **1.92** | **1.93** | 1.5022 → 1.0543 | 49.8 / 50.2 |

*Joint loss breakdown at official `GBS=64`: VLM CE `1.100102 → 1.034750` (TPU) vs `1.100622 → 1.035421` (H100, diff `0.000671`); Expert FM MSE `0.286030 → 0.274771` (TPU) vs `0.286424 → 0.273965` (H100, diff `0.000806`). Empirical amortization check (`GBS=16 → 64`): TPU predicts `0.85` vs measured `0.87 samp/s` (`-3.0%`); H100 predicts `2.93` (`2.9344`) vs measured `2.87 samp/s` (`+2.2%`).*

![6-Camera AV Loss Curves](results/av6cam_loss_curves.png)

---

## Caveats & Scaling Path

1. **Single-chip throughput & multi-chip scaling**: A single 32 GB TPU v6e-1 reaches `0.16×–0.23×` of 1× H100 80GB on 1-Cam Robotics and `0.30×` on 6-Cam AV (`0.34×` same-algorithm Dense SDPA). Scaling out to `v6e-4` or `v6e-8` with DP/FSDP recovers wall-clock parity while moving FP32 optimizer state into sharded HBM (eliminating `HostMasterAdamW` PCIe overhead).
2. **One-time XLA compilation**: `torch.compile(backend="tpu")` incurs a one-time `~111–171s` first-step compile (cached via `TORCH_TPU_COMPILATION_CACHE_DIR`), negligible over multi-hour SFT runs.
3. **Compiled RNG trace note (1-Cam Robotics)**: `tpu_v6e1_dense_mb2_gc_compile_gbs16` shows slightly different per-step stochastic flow-matching noise draws (`0.9707 → 0.3215` over 10 steps) compared to eager (`1.0460 → 0.3391` over 12 steps), while converging to the same final loss (`~0.32`). On 6-Cam AV, compiled TPU and H100 `hf_flash` match to `0.000135` final loss difference.

---

## Reproduce

```bash
# 1. Strict Modal H100 80GB benchmarks (gpu="H100!")
modal run scripts/modal_train.py --suite strict_h100      # 1-Camera Robotics
modal run scripts/modal_train_av.py --suite strict_h100   # 6-Camera AV

# 2. Modal default H100 suite (note: may transparently serve H200)
modal run scripts/modal_train.py --suite all

# 3. GCP Cloud TPU v6e-1 benchmarks (project: tpu-builders-509006, with auto-delete trap)
ALLOW_CREATE=1 bash scripts/tpu_run.sh                    # 1-Camera Robotics
ALLOW_CREATE=1 bash scripts/tpu_av_run.sh                 # 6-Camera AV

# 4. Regenerate combined report, all 5 benchmark charts, and 2 I/O example charts
PYTHONPATH=src python3 -m a2e_bench.analyze --results-dir results

# 5. Run all unit tests (17 tests across Robotics, AV, pricing, analysis, and I/O examples)
PYTHONPATH=src python3 -m pytest -v tests/test_bench.py tests/test_av.py
```

---

<details>
<summary><strong>Reference Cost Sensitivity Appendix (Nov 2026 list rates — prices change frequently)</strong></summary>

Cloud hardware pricing varies by region, commitment, and spot availability. To translate the measured throughputs above into your own rates (`$/1k samples = hourly_rate / (samp_per_s × 3.6)`), see the full breakdown in [`results/report.md`](results/report.md) and reference snapshot below (GCP TPU v6e `us-east1`/`us-east5` list tiers vs Modal H100 `$3.9492/h` GPU-only / `$4.8380/h` 8c/64G container, exact ratio `1.23×`):

- **1-Cam Robotics** (2,048,000-sample full SFT):
  - Raw measured (`1.67` TPU vs `10.24 samp/s` H100): TPU v6e-1 Spot (`$0.671/h`) `$0.1113/1k` (`$228`) vs H100 GPU-only `$0.1072/1k` (`$219`, `1.04×`) / Container `$0.1313/1k` (`$269`, `0.85×`).
  - Projected `GBS=1024` (`2.38` TPU vs `10.46 samp/s` H100): TPU Spot `$0.0783/1k` (`$160`, `0.75×` GPU-only / `0.61×` container); 3y CUD `$0.1423/1k` (`1.36×`); Flex-start `$0.1575/1k` (`1.50×`); 1y CUD `$0.2205/1k` (`2.10×`); On-demand `$0.3149/1k` (`3.00×`).
- **6-Cam AV** (direct measured official `GBS=64`, `0.8723` TPU vs `2.9071` raw / `2.9344` proj / `2.8707` direct `GBS=64` H100):
  - TPU Spot `$0.2137/1k` (`0.57×` vs H100 GPU-only `$0.3774/1k`, `0.46×` vs H100 Container `$0.4623/1k`; direct `GBS=64` vs H100 `$0.3821/1k` = `0.56×` / `$0.4681/1k` = `0.46×`).
  - TPU 3y CUD `$0.3885/1k` (`1.03×` vs GPU-only, `0.84×` vs Container); Flex-start `$0.4299/1k` (`1.14×` vs GPU-only, `0.93×` vs Container); 1y CUD `$0.6019/1k` (`1.59×`); On-demand `$0.8598/1k` (`2.28×`).

![1-Camera Robotics Reference Cost Sensitivity](results/cost_comparison.png)
![6-Camera AV Reference Cost Sensitivity](results/av6cam_cost_comparison.png)

</details>
