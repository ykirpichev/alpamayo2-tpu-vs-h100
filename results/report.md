# Alpamayo 2 Edge (2.6B VLA): Cloud TPU v6e vs Modal H100 Finetuning & Cost Report (1-Cam Robotics & 6-Cam AV)

Models: `nvidia/Alpamayo2-Edge-Robotics` (`633166207f03`, 2,319,523,059 trainable / 2,634,369,779 total, 16 frozen) | `nvidia/Alpamayo2-Edge` (`b92b6aa326bd`, 2,651,163,378 trainable / 2,651,163,378 total, 0 frozen) — BF16 compute + FP32 master weights.

## Hardware Transparency & Numerical Parity

- **Modal `gpu="H100"` vs strict `gpu="H100!"`**: Modal's default `gpu="H100"` transparently served **`NVIDIA H200`** (141 GB HBM3e) while billing at Modal's H100 rate (`$3.9492/hr` GPU-only, `$4.8380/hr` for 8 vCPU / 64 GiB RAM container). Strict `NVIDIA H100 80GB HBM3` runs use `gpu="H100!"` and are reported in a completely separate bucket below so H200 and H100 80GB are never conflated.
- **Strict Modal H100 80GB runs**: 7 run(s) verified on `NVIDIA H100 80GB HBM3`.
- **GCP Cloud TPU v6e runs**: 7 run(s) verified on `Cloud TPU v6e-1`.
- **Dense SDPA vs Packed FlashAttention-2 parity [1-Cam Robotics] (NVIDIA H100 80GB HBM3)**: `dense_loss=0.011739`, `packed_loss=0.010739`, `abs_diff=0.001000`.
- **Dense SDPA vs Packed FlashAttention-2 parity [1-Cam Robotics] (NVIDIA H200)**: `dense_loss=0.032840`, `packed_loss=0.034889`, `abs_diff=0.002049`.
- **Dense SDPA vs Native HF Joint Forward parity [6-Cam AV] (NVIDIA H100 80GB HBM3)**: `dense_loss=1.266458`, `hf_loss=1.265873`, `abs_diff=0.000585` (`vlm_ce_diff=0.000373`, `expert_diff=0.000212`).

## Cross-Task Comparison: 1-Camera Robotics vs 6-Camera AV

Side-by-side scaling summary showing how 6 surround cameras affect sequence length, visual patches/sample, throughput, and cost per 1,000 samples (projected at each task's official recipe GBS: `1024` for Robotics, `64` for 6-cam AV):

| Task | Platform | Best Run (Raw / Proj) | Seq Len | Vis Patches/sample | Raw samp/s | Projected Official-GBS samp/s | Raw $/1k | Projected $/1k |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1-Cam Robotics** | TPU v6e Spot ($0.671/chip-h) | `tpu_v6e1_dense_mb4_gc_gbs64` / `tpu_v6e1_dense_mb2_gc_compile_gbs16` | 1408 | 4,932 | 1.67 | **2.38** | $0.1113 | **$0.0783** |
| **1-Cam Robotics** | TPU v6e On-demand ($2.70/chip-h) | `tpu_v6e1_dense_mb4_gc_gbs64` / `tpu_v6e1_dense_mb2_gc_compile_gbs16` | 1408 | 4,932 | 1.67 | **2.38** | $0.4478 | **$0.3149** |
| **1-Cam Robotics** | Strict H100 80GB GPU-only ($3.95/h) | `h100_80g_packed_flash_mb4_gbs64` / `h100_80g_packed_flash_mb4_gbs16` | 1395 | 4,932 | 10.24 | **10.46** | $0.1072 | **$0.1049** |
| **1-Cam Robotics** | Strict H100 80GB Ctr 8c/64G ($4.84/h) | `h100_80g_packed_flash_mb4_gbs64` / `h100_80g_packed_flash_mb4_gbs16` | 1395 | 4,932 | 10.24 | **10.46** | $0.1313 | **$0.1285** |
| **6-Cam AV** | TPU v6e Spot ($0.671/chip-h) | `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64` | 3584 | 11,568 | 0.87 | **0.87** | $0.2137 | **$0.2137** |
| **6-Cam AV** | TPU v6e On-demand ($2.70/chip-h) | `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64` | 3584 | 11,568 | 0.87 | **0.87** | $0.8598 | **$0.8598** |
| **6-Cam AV** | Strict H100 80GB GPU-only ($3.95/h) | `h100_80g_av6cam_hf_flash_mb1_gbs16` | 3415 | 11,568 | 2.91 | **2.93** | $0.3774 | **$0.3738** |
| **6-Cam AV** | Strict H100 80GB Ctr 8c/64G ($4.84/h) | `h100_80g_av6cam_hf_flash_mb1_gbs16` | 3415 | 11,568 | 2.91 | **2.93** | $0.4623 | **$0.4580** |

## Task: 1-Camera Robotics (`Alpamayo2-Edge-Robotics`)

### 1. Measured Runs (Raw Steady-State Throughput)

All timings below are raw measured steady-state medians after warmup (`bench_warmup_steps`). Memory is reported as `allocated / reserved GiB` on CUDA (`-` where TorchTPU does not expose peak HBM).

| Run | Platform Group | Hardware | Mode | Flags | Opt | MB / GBS | 1st Step (s) | Steady Step (s) | Fwd+Bwd (s) | Opt (s) | Opt % | Measured samp/s | Loss (start → end) | Peak Mem (GiB) |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `tpu_v6e1_dense_mb2_gc_compile_gbs16` | Cloud TPU v6e | Cloud TPU v6e-1 | `dense` | pad=1408, gc, compile | `host_adamw` | 2 / 16 | 110.56 | 11.83 | 6.54 | 5.34 | 45.1% | **1.35** | 0.9707 → 0.3215 | - |
| `tpu_v6e1_dense_mb2_gc_gbs16` | Cloud TPU v6e | Cloud TPU v6e-1 | `dense` | pad=1408, gc | `host_adamw` | 2 / 16 | 30.69 | 14.85 | 7.38 | 7.49 | 50.4% | **1.08** | 1.0460 → 0.3391 | - |
| `tpu_v6e1_dense_mb4_gc_gbs16` | Cloud TPU v6e | Cloud TPU v6e-1 | `dense` | pad=1408, gc | `host_adamw` | 4 / 16 | 73.96 | 14.33 | 7.90 | 6.34 | 44.3% | **1.12** | 1.0500 → 0.3567 | - |
| `tpu_v6e1_dense_mb4_gc_gbs64` | Cloud TPU v6e | Cloud TPU v6e-1 | `dense` | pad=1408, gc | `host_adamw` | 4 / 64 | 65.67 | 38.22 | 31.95 | 6.08 | 15.9% | **1.67** | 1.2572 → 0.5664 | - |
| `h100_80g_dense_sdpa_pad1408_mb4_gbs16` | Modal H100 80GB (strict) | NVIDIA H100 80GB HBM3 | `dense` | pad=1408 | `device_adamw` | 4 / 16 | 2.28 | 1.86 | 1.77 | 0.06 | 3.4% | **8.59** | 1.0615 → 0.3217 | 69.6 / 72.1 |
| `h100_80g_packed_flash_mb4_gbs16` | Modal H100 80GB (strict) | NVIDIA H100 80GB HBM3 | `packed_flash` | - | `device_adamw` | 4 / 16 | 1.86 | 1.59 | 1.50 | 0.06 | 3.9% | **10.06** | 1.0587 → 0.3171 | 66.1 / 72.5 |
| `h100_80g_packed_flash_mb4_gbs64` | Modal H100 80GB (strict) | NVIDIA H100 80GB HBM3 | `packed_flash` | - | `device_adamw` | 4 / 64 | 6.70 | 6.25 | 6.06 | 0.07 | 1.0% | **10.24** | 1.2642 → 0.5657 | 66.1 / 72.7 |
| `h100_dense_sdpa_mb4_gbs16` | Modal H200 (H100 price) | NVIDIA H200 | `dense` | pad=2048 | `device_adamw` | 4 / 16 | 2.90 | 2.24 | 2.14 | 0.06 | 2.6% | **7.14** | 1.0615 → 0.3285 | 76.5 / 79.1 |
| `h100_dense_sdpa_mb8_gc_gbs16` | Modal H200 (H100 price) | NVIDIA H200 | `dense` | pad=2048, gc | `device_adamw` | 8 / 16 | 2.81 | 2.38 | 2.29 | 0.06 | 2.4% | **6.74** | 1.0615 → 0.3149 | 81.6 / 83.8 |
| `h100_packed_flash_mb4_gbs16` | Modal H200 (H100 price) | NVIDIA H200 | `packed_flash` | - | `device_adamw` | 4 / 16 | 2.62 | 1.58 | 1.49 | 0.06 | 3.6% | **10.10** | 1.0587 → 0.3193 | 66.1 / 72.5 |

### 2. Raw Measured vs Projected Full-SFT (`GBS=1024`) Throughput

The official NVIDIA SFT recipe (`NVlabs/alpamayo-recipes`) uses **`GBS=1024` × `2,000` updates = `2,048,000` sample-passes** (256 micro-batches per update at `MB=4`, or 512 micro-batches at `MB=2`). At small benchmark batch sizes (`GBS=16`), host-side `HostMasterAdamW` runs more frequently than in full SFT. We report **both** raw measured throughput and the amortized-optimizer projection side by side and never conflate them:

```text
non_opt_s = max(steady_step_s - steady_opt_s, steady_fwd_bwd_s + steady_data_s)
projected_step_s(GBS=1024) = (1024 / measured_GBS) * non_opt_s + steady_opt_s
projected_samp_per_s(GBS=1024) = 1024 / projected_step_s(GBS=1024)
```

| Run | Platform Group | MB / GBS | Micro-batches @ GBS=1024 | Measured Opt % | Raw Measured samp/s | Projected Opt % @ GBS=1024 | Projected samp/s @ GBS=1024 | Uplift |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tpu_v6e1_dense_mb2_gc_compile_gbs16` | Cloud TPU v6e | 2 / 16 | 512 | 45.1% | 1.35 | 1.24% | **2.38** | +76.1% |
| `tpu_v6e1_dense_mb2_gc_gbs16` | Cloud TPU v6e | 2 / 16 | 512 | 50.4% | 1.08 | 1.54% | **2.10** | +95.3% |
| `tpu_v6e1_dense_mb4_gc_gbs16` | Cloud TPU v6e | 4 / 16 | 256 | 44.3% | 1.12 | 1.23% | **1.98** | +77.3% |
| `tpu_v6e1_dense_mb4_gc_gbs64` | Cloud TPU v6e | 4 / 64 | 256 | 15.9% | 1.67 | 1.17% | **1.96** | +17.3% |
| `h100_80g_dense_sdpa_pad1408_mb4_gbs16` | Modal H100 80GB (strict) | 4 / 16 | 256 | 3.4% | 8.59 | 0.05% | **8.89** | +3.4% |
| `h100_80g_packed_flash_mb4_gbs16` | Modal H100 80GB (strict) | 4 / 16 | 256 | 3.9% | 10.06 | 0.06% | **10.46** | +4.0% |
| `h100_80g_packed_flash_mb4_gbs64` | Modal H100 80GB (strict) | 4 / 64 | 256 | 1.0% | 10.24 | 0.07% | **10.34** | +1.0% |
| `h100_dense_sdpa_mb4_gbs16` | Modal H200 (H100 price) | 4 / 16 | 256 | 2.6% | 7.14 | 0.04% | **7.33** | +2.6% |
| `h100_dense_sdpa_mb8_gc_gbs16` | Modal H200 (H100 price) | 8 / 16 | 128 | 2.4% | 6.74 | 0.04% | **6.90** | +2.4% |
| `h100_packed_flash_mb4_gbs16` | Modal H200 (H100 price) | 4 / 16 | 256 | 3.6% | 10.10 | 0.06% | **10.46** | +3.6% |

#### Empirical Amortization Sanity Check

- `tpu_v6e1_dense_mb4_gc_gbs16` (GBS=16, measured `1.12` samp/s) projects `1.67` samp/s at GBS=64 vs actual `tpu_v6e1_dense_mb4_gc_gbs64` measured `1.67` samp/s (model delta `-0.2%`).
- `h100_80g_packed_flash_mb4_gbs16` (GBS=16, measured `10.06` samp/s) projects `10.36` samp/s at GBS=64 vs actual `h100_80g_packed_flash_mb4_gbs64` measured `10.24` samp/s (model delta `+1.2%`).

### 3. Cost Comparison — Raw Measured Steady-State Throughput

Uses each platform's fastest **raw measured** steady-state `samp/s` (no optimizer amortization beyond the run's measured GBS). Full-run reference budget = **2,048,000 sample-passes**.

| Platform & Pricing Tier | Best Measured Run | $/hr | Raw Measured samp/s | $/1k samples | Full SFT (hrs, 1 unit) | Full SFT ($) | Source |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **tpu-v6e-1 — Spot** | `tpu_v6e1_dense_mb4_gc_gbs64` | $0.6710 | 1.67 | **$0.1113** | 339.7 h | **$228** | GCP TPU v6e Spot us-east1 ($0.671/chip-h) |
| **tpu-v6e-1 — 3-year CUD** | `tpu_v6e1_dense_mb4_gc_gbs64` | $1.2200 | 1.67 | **$0.2024** | 339.7 h | **$414** | GCP 3y CUD us-east1/us-east5 ($1.22/chip-h) |
| **tpu-v6e-1 — Flex-start / DWS** | `tpu_v6e1_dense_mb4_gc_gbs64` | $1.3500 | 1.67 | **$0.2239** | 339.7 h | **$459** | GCP DWS Flex-start ($1.35/chip-h) |
| **tpu-v6e-1 — 1-year CUD** | `tpu_v6e1_dense_mb4_gc_gbs64` | $1.8900 | 1.67 | **$0.3135** | 339.7 h | **$642** | GCP 1y CUD us-east1/us-east5 ($1.89/chip-h) |
| **tpu-v6e-1 — On-demand** | `tpu_v6e1_dense_mb4_gc_gbs64` | $2.7000 | 1.67 | **$0.4478** | 339.7 h | **$917** | GCP TPU v6e On-demand us-east1 ($2.70/chip-h) |
| **modal-h100-80g-1x — GPU only** | `h100_80g_packed_flash_mb4_gbs64` | $3.9492 | 10.24 | **$0.1072** | 55.6 h | **$219** | Modal strict H100! list ($3.9492/GPU-h x 1) |
| **modal-h100-80g-1x — Container (8c/64G)** | `h100_80g_packed_flash_mb4_gbs64` | $4.8380 | 10.24 | **$0.1313** | 55.6 h | **$269** | Modal strict H100! + 8 vCPU + 64 GiB RAM |
| **modal-h200-at-h100-price-1x — GPU only** | `h100_packed_flash_mb4_gbs16` | $3.9492 | 10.10 | **$0.1087** | 56.4 h | **$223** | Modal gpu="H100" (served H200, billed at H100 rate $3.9492/GPU-h x 1) |
| **modal-h200-at-h100-price-1x — Container (8c/64G)** | `h100_packed_flash_mb4_gbs16` | $4.8380 | 10.10 | **$0.1331** | 56.4 h | **$273** | Modal gpu="H100" (served H200, billed at H100 rate + 8 vCPU + 64 GiB RAM) |

#### Headline Cost Ratios — Raw Measured (`< 1.0x` means TPU is cheaper)

##### TPU v6e vs Strict Modal H100 80GB (Best vs Best, Raw Measured)

- **TPU (`tpu_v6e1_dense_mb4_gc_gbs64`)**: `1.67` samp/s vs **Strict Modal H100 80GB (`h100_80g_packed_flash_mb4_gbs64`)**: `10.24` samp/s (throughput ratio TPU / GPU = **0.16x**)
- **TPU Spot ($0.671/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 1.04x (4% costlier)
- **TPU Spot ($0.671/h) vs Strict Modal H100 80GB (Container 8c/64G $4.838/h)**: 0.85x (15% cheaper)
- **TPU 3y CUD ($1.220/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 1.89x (89% costlier)
- **TPU Flex-start ($1.350/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 2.09x (109% costlier)
- **TPU 1y CUD ($1.890/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 2.93x (193% costlier)
- **TPU On-demand ($2.700/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 4.18x (318% costlier)

##### TPU v6e vs Strict Modal H100 80GB (Dense SDPA vs Dense SDPA Parity, Raw Measured)

- **TPU (`tpu_v6e1_dense_mb4_gc_gbs64`)**: `1.67` samp/s vs **Strict Modal H100 80GB (Dense SDPA) (`h100_80g_dense_sdpa_pad1408_mb4_gbs16`)**: `8.59` samp/s (throughput ratio TPU / GPU = **0.19x**)
- **TPU Spot ($0.671/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 0.87x (13% cheaper)
- **TPU Spot ($0.671/h) vs Strict Modal H100 80GB (Dense SDPA) (Container 8c/64G $4.838/h)**: 0.71x (29% cheaper)
- **TPU 3y CUD ($1.220/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 1.58x (58% costlier)
- **TPU Flex-start ($1.350/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 1.75x (75% costlier)
- **TPU 1y CUD ($1.890/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 2.45x (145% costlier)
- **TPU On-demand ($2.700/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 3.51x (251% costlier)

##### TPU v6e vs Modal H200 Served at H100 Price (`gpu="H100"`, Raw Measured)

- **TPU (`tpu_v6e1_dense_mb4_gc_gbs64`)**: `1.67` samp/s vs **Modal H200 (H100 price) (`h100_packed_flash_mb4_gbs16`)**: `10.10` samp/s (throughput ratio TPU / GPU = **0.17x**)
- **TPU Spot ($0.671/h) vs Modal H200 (H100 price) (GPU-only $3.949/h)**: 1.02x (2% costlier)
- **TPU Spot ($0.671/h) vs Modal H200 (H100 price) (Container 8c/64G $4.838/h)**: 0.84x (16% cheaper)
- **TPU 3y CUD ($1.220/h) vs Modal H200 (H100 price) (GPU-only $3.949/h)**: 1.86x (86% costlier)
- **TPU Flex-start ($1.350/h) vs Modal H200 (H100 price) (GPU-only $3.949/h)**: 2.06x (106% costlier)
- **TPU 1y CUD ($1.890/h) vs Modal H200 (H100 price) (GPU-only $3.949/h)**: 2.88x (188% costlier)
- **TPU On-demand ($2.700/h) vs Modal H200 (H100 price) (GPU-only $3.949/h)**: 4.12x (312% costlier)

### 4. Cost Comparison — Projected Full SFT (`GBS=1024`, Amortized Optimizer)

Uses each platform's fastest **projected `GBS=1024`** throughput where per-step optimizer time (`HostMasterAdamW` on TPU, `DeviceAdamW` on GPU) is amortized across `1024 / MB` micro-batches.

| Platform & Pricing Tier | Source Run | $/hr | Projected samp/s (GBS=1024) | $/1k samples | Full SFT (hrs, 1 unit) | Full SFT ($) | Source |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **tpu-v6e-1 — Spot** | `tpu_v6e1_dense_mb2_gc_compile_gbs16` | $0.6710 | 2.38 | **$0.0783** | 238.9 h | **$160** | GCP TPU v6e Spot us-east1 ($0.671/chip-h) |
| **tpu-v6e-1 — 3-year CUD** | `tpu_v6e1_dense_mb2_gc_compile_gbs16` | $1.2200 | 2.38 | **$0.1423** | 238.9 h | **$291** | GCP 3y CUD us-east1/us-east5 ($1.22/chip-h) |
| **tpu-v6e-1 — Flex-start / DWS** | `tpu_v6e1_dense_mb2_gc_compile_gbs16` | $1.3500 | 2.38 | **$0.1575** | 238.9 h | **$322** | GCP DWS Flex-start ($1.35/chip-h) |
| **tpu-v6e-1 — 1-year CUD** | `tpu_v6e1_dense_mb2_gc_compile_gbs16` | $1.8900 | 2.38 | **$0.2205** | 238.9 h | **$451** | GCP 1y CUD us-east1/us-east5 ($1.89/chip-h) |
| **tpu-v6e-1 — On-demand** | `tpu_v6e1_dense_mb2_gc_compile_gbs16` | $2.7000 | 2.38 | **$0.3149** | 238.9 h | **$645** | GCP TPU v6e On-demand us-east1 ($2.70/chip-h) |
| **modal-h100-80g-1x — GPU only** | `h100_80g_packed_flash_mb4_gbs16` | $3.9492 | 10.46 | **$0.1049** | 54.4 h | **$215** | Modal strict H100! list ($3.9492/GPU-h x 1) |
| **modal-h100-80g-1x — Container (8c/64G)** | `h100_80g_packed_flash_mb4_gbs16` | $4.8380 | 10.46 | **$0.1285** | 54.4 h | **$263** | Modal strict H100! + 8 vCPU + 64 GiB RAM |
| **modal-h200-at-h100-price-1x — GPU only** | `h100_packed_flash_mb4_gbs16` | $3.9492 | 10.46 | **$0.1049** | 54.4 h | **$215** | Modal gpu="H100" (served H200, billed at H100 rate $3.9492/GPU-h x 1) |
| **modal-h200-at-h100-price-1x — Container (8c/64G)** | `h100_packed_flash_mb4_gbs16` | $4.8380 | 10.46 | **$0.1285** | 54.4 h | **$263** | Modal gpu="H100" (served H200, billed at H100 rate + 8 vCPU + 64 GiB RAM) |

#### Headline Cost Ratios — Projected Full SFT (`GBS=1024`, `< 1.0x` means TPU is cheaper)

##### TPU v6e vs Strict Modal H100 80GB (Best vs Best, Projected GBS=1024)

- **TPU (`tpu_v6e1_dense_mb2_gc_compile_gbs16`)**: `2.38` samp/s vs **Strict Modal H100 80GB (`h100_80g_packed_flash_mb4_gbs16`)**: `10.46` samp/s (throughput ratio TPU / GPU = **0.23x**)
- **TPU Spot ($0.671/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 0.75x (25% cheaper)
- **TPU Spot ($0.671/h) vs Strict Modal H100 80GB (Container 8c/64G $4.838/h)**: 0.61x (39% cheaper)
- **TPU 3y CUD ($1.220/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 1.36x (36% costlier)
- **TPU Flex-start ($1.350/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 1.50x (50% costlier)
- **TPU 1y CUD ($1.890/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 2.10x (110% costlier)
- **TPU On-demand ($2.700/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 3.00x (200% costlier)

##### TPU v6e vs Strict Modal H100 80GB (Dense SDPA vs Dense SDPA Parity, Projected GBS=1024)

- **TPU (`tpu_v6e1_dense_mb2_gc_compile_gbs16`)**: `2.38` samp/s vs **Strict Modal H100 80GB (Dense SDPA) (`h100_80g_dense_sdpa_pad1408_mb4_gbs16`)**: `8.89` samp/s (throughput ratio TPU / GPU = **0.27x**)
- **TPU Spot ($0.671/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 0.63x (37% cheaper)
- **TPU Spot ($0.671/h) vs Strict Modal H100 80GB (Dense SDPA) (Container 8c/64G $4.838/h)**: 0.52x (48% cheaper)
- **TPU 3y CUD ($1.220/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 1.15x (15% costlier)
- **TPU Flex-start ($1.350/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 1.28x (28% costlier)
- **TPU 1y CUD ($1.890/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 1.79x (79% costlier)
- **TPU On-demand ($2.700/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 2.55x (155% costlier)

##### TPU v6e vs Modal H200 Served at H100 Price (`gpu="H100"`, Projected GBS=1024)

- **TPU (`tpu_v6e1_dense_mb2_gc_compile_gbs16`)**: `2.38` samp/s vs **Modal H200 (H100 price) (`h100_packed_flash_mb4_gbs16`)**: `10.46` samp/s (throughput ratio TPU / GPU = **0.23x**)
- **TPU Spot ($0.671/h) vs Modal H200 (H100 price) (GPU-only $3.949/h)**: 0.75x (25% cheaper)
- **TPU Spot ($0.671/h) vs Modal H200 (H100 price) (Container 8c/64G $4.838/h)**: 0.61x (39% cheaper)
- **TPU 3y CUD ($1.220/h) vs Modal H200 (H100 price) (GPU-only $3.949/h)**: 1.36x (36% costlier)
- **TPU Flex-start ($1.350/h) vs Modal H200 (H100 price) (GPU-only $3.949/h)**: 1.50x (50% costlier)
- **TPU 1y CUD ($1.890/h) vs Modal H200 (H100 price) (GPU-only $3.949/h)**: 2.10x (110% costlier)
- **TPU On-demand ($2.700/h) vs Modal H200 (H100 price) (GPU-only $3.949/h)**: 3.00x (200% costlier)

## Task: 6-Camera Autonomous Driving (`av_6cam`)

Model: `nvidia/Alpamayo2-Edge` (`b92b6aa326bd3e2235db28f248ad5a30b5890e64`, 2,651,163,378 trainable / 2,651,163,378 total params, 0 frozen tensors). Input: **6 surround cameras, 22 RGB frames/sample** (2,892 visual tokens / 11,568 patches), joint VLM CE + detached-KV trajectory expert flow-matching loss, official `GBS=64` (`configs/sft_base.yaml`).

### 1. Measured Runs (Raw Steady-State Throughput)

All timings below are raw measured steady-state medians after warmup (`bench_warmup_steps`). Memory is reported as `allocated / reserved GiB` on CUDA (`-` where TorchTPU does not expose peak HBM).

| Run | Platform Group | Hardware | Mode | Flags | Opt | MB / GBS | 1st Step (s) | Steady Step (s) | Fwd+Bwd (s) | Opt (s) | Opt % | Measured samp/s | Loss (start → end) | Peak Mem (GiB) |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs16` | Cloud TPU v6e | Cloud TPU v6e-1 | `dense` | pad=3584, gc, compile | `host_adamw` | 1 / 16 | 122.87 | 23.90 | 17.04 | 6.65 | 27.8% | **0.67** | 1.4300 → 1.0886 | - |
| `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64` | Cloud TPU v6e | Cloud TPU v6e-1 | `dense` | pad=3584, gc, compile | `host_adamw` | 1 / 64 | 170.96 | 73.37 | 66.51 | 6.12 | 8.3% | **0.87** | 1.3861 → 1.3095 | - |
| `tpu_v6e1_av6cam_dense_mb1_gc_gbs16` | Cloud TPU v6e | Cloud TPU v6e-1 | `dense` | pad=3584, gc | `host_adamw` | 1 / 16 | 85.74 | 29.29 | 22.60 | 6.53 | 22.3% | **0.55** | 1.4305 → 1.0878 | - |
| `h100_80g_av6cam_dense_sdpa_pad3584_mb1_gbs16` | Modal H100 80GB (strict) | NVIDIA H100 80GB HBM3 | `dense` | pad=3584 | `device_adamw` | 1 / 16 | 6.68 | 6.15 | 5.97 | 0.07 | 1.2% | **2.60** | 1.4310 → 1.0853 | 61.5 / 65.2 |
| `h100_80g_av6cam_dense_sdpa_pad3584_mb2_gc_gbs16` | Modal H100 80GB (strict) | NVIDIA H100 80GB HBM3 | `dense` | pad=3584, gc | `device_adamw` | 2 / 16 | 8.60 | 8.35 | 8.20 | 0.07 | 0.9% | **1.92** | 1.5022 → 1.0543 | 49.8 / 50.2 |
| `h100_80g_av6cam_hf_flash_mb1_gbs16` | Modal H100 80GB (strict) | NVIDIA H100 80GB HBM3 | `hf_flash` | - | `device_adamw` | 1 / 16 | 6.28 | 5.50 | 5.36 | 0.07 | 1.3% | **2.91** | 1.4316 → 1.0888 | 65.1 / 68.5 |
| `h100_80g_av6cam_hf_flash_mb1_gbs64` | Modal H100 80GB (strict) | NVIDIA H100 80GB HBM3 | `hf_flash` | - | `device_adamw` | 1 / 64 | 22.76 | 22.29 | 21.90 | 0.07 | 0.3% | **2.87** | 1.3870 → 1.3094 | 65.1 / 70.3 |

### 2. Raw Measured vs Projected Full-SFT (`GBS=64`) Throughput

The official NVIDIA 6-camera AV SFT recipe (`configs/sft_base.yaml`) uses **`GBS=64`** (64 micro-batches per update at `MB=1`, or 32 micro-batches at `MB=2`). For cross-task cost comparability, projected full-run totals also scale to the `2,048,000`-sample reference budget alongside exact `$/1k samples`. At small benchmark batch sizes (`GBS=16`), host-side `HostMasterAdamW` runs more frequently than in full SFT. We report **both** raw measured throughput and the amortized-optimizer projection side by side and never conflate them:

```text
non_opt_s = max(steady_step_s - steady_opt_s, steady_fwd_bwd_s + steady_data_s)
projected_step_s(GBS=64) = (64 / measured_GBS) * non_opt_s + steady_opt_s
projected_samp_per_s(GBS=64) = 64 / projected_step_s(GBS=64)
```

| Run | Platform Group | MB / GBS | Micro-batches @ GBS=64 | Measured Opt % | Raw Measured samp/s | Projected Opt % @ GBS=64 | Projected samp/s @ GBS=64 | Uplift |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs16` | Cloud TPU v6e | 1 / 16 | 64 | 27.8% | 0.67 | 8.79% | **0.85** | +26.4% |
| `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64` | Cloud TPU v6e | 1 / 64 | 64 | 8.3% | 0.87 | 8.34% | **0.87** | +0.0% |
| `tpu_v6e1_av6cam_dense_mb1_gc_gbs16` | Cloud TPU v6e | 1 / 16 | 64 | 22.3% | 0.55 | 6.69% | **0.66** | +20.0% |
| `h100_80g_av6cam_dense_sdpa_pad3584_mb1_gbs16` | Modal H100 80GB (strict) | 1 / 16 | 64 | 1.2% | 2.60 | 0.29% | **2.62** | +0.9% |
| `h100_80g_av6cam_dense_sdpa_pad3584_mb2_gc_gbs16` | Modal H100 80GB (strict) | 2 / 16 | 32 | 0.9% | 1.92 | 0.22% | **1.93** | +0.6% |
| `h100_80g_av6cam_hf_flash_mb1_gbs16` | Modal H100 80GB (strict) | 1 / 16 | 64 | 1.3% | 2.91 | 0.32% | **2.93** | +0.9% |
| `h100_80g_av6cam_hf_flash_mb1_gbs64` | Modal H100 80GB (strict) | 1 / 64 | 64 | 0.3% | 2.87 | 0.32% | **2.87** | +0.0% |

#### Empirical Amortization Sanity Check

- `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs16` (GBS=16, measured `0.67` samp/s) projects `0.85` samp/s at GBS=64 vs actual `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64` measured `0.87` samp/s (model delta `-3.0%`).
- `h100_80g_av6cam_hf_flash_mb1_gbs16` (GBS=16, measured `2.91` samp/s) projects `2.93` samp/s at GBS=64 vs actual `h100_80g_av6cam_hf_flash_mb1_gbs64` measured `2.87` samp/s (model delta `+2.2%`).

### 3. Cost Comparison — Raw Measured Steady-State Throughput

Uses each platform's fastest **raw measured** steady-state `samp/s` (no optimizer amortization beyond the run's measured GBS). Full-run reference budget = **2,048,000 sample-passes**.

| Platform & Pricing Tier | Best Measured Run | $/hr | Raw Measured samp/s | $/1k samples | Full SFT (hrs, 1 unit) | Full SFT ($) | Source |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **tpu-v6e-1 — Spot** | `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64` | $0.6710 | 0.87 | **$0.2137** | 652.2 h | **$438** | GCP TPU v6e Spot us-east1 ($0.671/chip-h) |
| **tpu-v6e-1 — 3-year CUD** | `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64` | $1.2200 | 0.87 | **$0.3885** | 652.2 h | **$796** | GCP 3y CUD us-east1/us-east5 ($1.22/chip-h) |
| **tpu-v6e-1 — Flex-start / DWS** | `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64` | $1.3500 | 0.87 | **$0.4299** | 652.2 h | **$880** | GCP DWS Flex-start ($1.35/chip-h) |
| **tpu-v6e-1 — 1-year CUD** | `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64` | $1.8900 | 0.87 | **$0.6019** | 652.2 h | **$1,233** | GCP 1y CUD us-east1/us-east5 ($1.89/chip-h) |
| **tpu-v6e-1 — On-demand** | `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64` | $2.7000 | 0.87 | **$0.8598** | 652.2 h | **$1,761** | GCP TPU v6e On-demand us-east1 ($2.70/chip-h) |
| **modal-h100-80g-1x — GPU only** | `h100_80g_av6cam_hf_flash_mb1_gbs16` | $3.9492 | 2.91 | **$0.3774** | 195.7 h | **$773** | Modal strict H100! list ($3.9492/GPU-h x 1) |
| **modal-h100-80g-1x — Container (8c/64G)** | `h100_80g_av6cam_hf_flash_mb1_gbs16` | $4.8380 | 2.91 | **$0.4623** | 195.7 h | **$947** | Modal strict H100! + 8 vCPU + 64 GiB RAM |

#### Headline Cost Ratios — Raw Measured (`< 1.0x` means TPU is cheaper)

##### TPU v6e vs Strict Modal H100 80GB (Best vs Best, Raw Measured)

- **TPU (`tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64`)**: `0.87` samp/s vs **Strict Modal H100 80GB (`h100_80g_av6cam_hf_flash_mb1_gbs16`)**: `2.91` samp/s (throughput ratio TPU / GPU = **0.30x**)
- **TPU Spot ($0.671/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 0.57x (43% cheaper)
- **TPU Spot ($0.671/h) vs Strict Modal H100 80GB (Container 8c/64G $4.838/h)**: 0.46x (54% cheaper)
- **TPU 3y CUD ($1.220/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 1.03x (3% costlier)
- **TPU Flex-start ($1.350/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 1.14x (14% costlier)
- **TPU 1y CUD ($1.890/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 1.59x (59% costlier)
- **TPU On-demand ($2.700/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 2.28x (128% costlier)

##### TPU v6e vs Strict Modal H100 80GB (Dense SDPA vs Dense SDPA Parity, Raw Measured)

- **TPU (`tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64`)**: `0.87` samp/s vs **Strict Modal H100 80GB (Dense SDPA) (`h100_80g_av6cam_dense_sdpa_pad3584_mb1_gbs16`)**: `2.60` samp/s (throughput ratio TPU / GPU = **0.34x**)
- **TPU Spot ($0.671/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 0.51x (49% cheaper)
- **TPU Spot ($0.671/h) vs Strict Modal H100 80GB (Dense SDPA) (Container 8c/64G $4.838/h)**: 0.41x (59% cheaper)
- **TPU 3y CUD ($1.220/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 0.92x (8% cheaper)
- **TPU Flex-start ($1.350/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 1.02x (2% costlier)
- **TPU 1y CUD ($1.890/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 1.43x (43% costlier)
- **TPU On-demand ($2.700/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 2.04x (104% costlier)

### 4. Cost Comparison — Projected Full SFT (`GBS=64`, Amortized Optimizer)

Uses each platform's fastest **projected `GBS=64`** throughput where per-step optimizer time (`HostMasterAdamW` on TPU, `DeviceAdamW` on GPU) is amortized across `64 / MB` micro-batches.

| Platform & Pricing Tier | Source Run | $/hr | Projected samp/s (GBS=64) | $/1k samples | Full SFT (hrs, 1 unit) | Full SFT ($) | Source |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **tpu-v6e-1 — Spot** | `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64` | $0.6710 | 0.87 | **$0.2137** | 652.2 h | **$438** | GCP TPU v6e Spot us-east1 ($0.671/chip-h) |
| **tpu-v6e-1 — 3-year CUD** | `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64` | $1.2200 | 0.87 | **$0.3885** | 652.2 h | **$796** | GCP 3y CUD us-east1/us-east5 ($1.22/chip-h) |
| **tpu-v6e-1 — Flex-start / DWS** | `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64` | $1.3500 | 0.87 | **$0.4299** | 652.2 h | **$880** | GCP DWS Flex-start ($1.35/chip-h) |
| **tpu-v6e-1 — 1-year CUD** | `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64` | $1.8900 | 0.87 | **$0.6019** | 652.2 h | **$1,233** | GCP 1y CUD us-east1/us-east5 ($1.89/chip-h) |
| **tpu-v6e-1 — On-demand** | `tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64` | $2.7000 | 0.87 | **$0.8598** | 652.2 h | **$1,761** | GCP TPU v6e On-demand us-east1 ($2.70/chip-h) |
| **modal-h100-80g-1x — GPU only** | `h100_80g_av6cam_hf_flash_mb1_gbs16` | $3.9492 | 2.93 | **$0.3738** | 193.9 h | **$766** | Modal strict H100! list ($3.9492/GPU-h x 1) |
| **modal-h100-80g-1x — Container (8c/64G)** | `h100_80g_av6cam_hf_flash_mb1_gbs16` | $4.8380 | 2.93 | **$0.4580** | 193.9 h | **$938** | Modal strict H100! + 8 vCPU + 64 GiB RAM |

#### Headline Cost Ratios — Projected Full SFT (`GBS=64`, `< 1.0x` means TPU is cheaper)

##### TPU v6e vs Strict Modal H100 80GB (Best vs Best, Projected GBS=64)

- **TPU (`tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64`)**: `0.87` samp/s vs **Strict Modal H100 80GB (`h100_80g_av6cam_hf_flash_mb1_gbs16`)**: `2.93` samp/s (throughput ratio TPU / GPU = **0.30x**)
- **TPU Spot ($0.671/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 0.57x (43% cheaper)
- **TPU Spot ($0.671/h) vs Strict Modal H100 80GB (Container 8c/64G $4.838/h)**: 0.47x (53% cheaper)
- **TPU 3y CUD ($1.220/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 1.04x (4% costlier)
- **TPU Flex-start ($1.350/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 1.15x (15% costlier)
- **TPU 1y CUD ($1.890/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 1.61x (61% costlier)
- **TPU On-demand ($2.700/h) vs Strict Modal H100 80GB (GPU-only $3.949/h)**: 2.30x (130% costlier)

##### TPU v6e vs Strict Modal H100 80GB (Dense SDPA vs Dense SDPA Parity, Projected GBS=64)

- **TPU (`tpu_v6e1_av6cam_dense_mb1_gc_compile_gbs64`)**: `0.87` samp/s vs **Strict Modal H100 80GB (Dense SDPA) (`h100_80g_av6cam_dense_sdpa_pad3584_mb1_gbs16`)**: `2.62` samp/s (throughput ratio TPU / GPU = **0.33x**)
- **TPU Spot ($0.671/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 0.51x (49% cheaper)
- **TPU Spot ($0.671/h) vs Strict Modal H100 80GB (Dense SDPA) (Container 8c/64G $4.838/h)**: 0.42x (58% cheaper)
- **TPU 3y CUD ($1.220/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 0.93x (7% cheaper)
- **TPU Flex-start ($1.350/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 1.03x (3% costlier)
- **TPU 1y CUD ($1.890/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 1.44x (44% costlier)
- **TPU On-demand ($2.700/h) vs Strict Modal H100 80GB (Dense SDPA) (GPU-only $3.949/h)**: 2.06x (106% costlier)
