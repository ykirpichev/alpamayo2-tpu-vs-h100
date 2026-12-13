"""Pricing tables, hardware classification, and cost projections for GCP Cloud TPU v6e vs Modal H100.

Prices match Google Cloud TPU list pricing (us-east1 / us-east5 / europe-west4, Nov 2026)
and Modal H100 pricing, matching the methodology in ykirpichev/tpu-vs-h100-llm-bench.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

# Reference full SFT run from NVlabs/alpamayo-recipes (sft_indoor.yaml):
# 2,000 optimizer updates x 1,024 samples/update = 2,048,000 sample-passes.
OFFICIAL_FULL_SFT_STEPS = 2000
OFFICIAL_FULL_SFT_GBS = 1024
OFFICIAL_FULL_SFT_SAMPLES = OFFICIAL_FULL_SFT_STEPS * OFFICIAL_FULL_SFT_GBS  # 2,048,000 samples

# Canonical hardware bucket keys used across analysis and charts
HW_TPU_V6E = "tpu_v6e"
HW_MODAL_H100_STRICT = "modal_h100_strict"
HW_MODAL_H200_AT_H100_PRICE = "modal_h200_at_h100_price"
HW_CUDA_OTHER = "cuda_other"

# Canonical task keys (1-camera Robotics vs 6-camera AV)
TASK_ROBOTICS_1CAM = "robotics_1cam"
TASK_AV_6CAM = "av_6cam"


@dataclass(frozen=True)
class PriceTier:
    platform: str
    tier: str
    hourly_usd: float
    chips: int
    source: str


TPU_V6E_1_TIERS = [
    PriceTier("tpu-v6e-1", "Spot", 0.671, 1, "GCP TPU v6e Spot us-east1 ($0.671/chip-h)"),
    PriceTier("tpu-v6e-1", "3-year CUD", 1.220, 1, "GCP 3y CUD us-east1/us-east5 ($1.22/chip-h)"),
    PriceTier("tpu-v6e-1", "Flex-start / DWS", 1.350, 1, "GCP DWS Flex-start ($1.35/chip-h)"),
    PriceTier("tpu-v6e-1", "1-year CUD", 1.890, 1, "GCP 1y CUD us-east1/us-east5 ($1.89/chip-h)"),
    PriceTier("tpu-v6e-1", "On-demand", 2.700, 1, "GCP TPU v6e On-demand us-east1 ($2.70/chip-h)"),
]

TPU_V6E_4_TIERS = [
    PriceTier("tpu-v6e-4", "Spot", 2.684, 4, "GCP TPU v6e-4 Spot ($0.671 x 4)"),
    PriceTier("tpu-v6e-4", "3-year CUD", 4.880, 4, "GCP 3y CUD ($1.22 x 4)"),
    PriceTier("tpu-v6e-4", "Flex-start / DWS", 5.400, 4, "GCP DWS Flex-start ($1.35 x 4)"),
    PriceTier("tpu-v6e-4", "1-year CUD", 7.560, 4, "GCP 1y CUD ($1.89 x 4)"),
    PriceTier("tpu-v6e-4", "On-demand", 10.800, 4, "GCP TPU v6e-4 On-demand ($2.70 x 4)"),
]

# Modal H100 pricing:
# GPU: $0.001097/s = $3.9492/hr
# CPU: $0.0000131/core-s = $0.04716/core-hr
# RAM: $0.00000222/GiB-s = $0.007992/GiB-hr
# Example 8-core, 64 GiB RAM container: $3.9492 + 8*0.04716 + 64*0.007992 = $4.8380/hr
MODAL_H100_GPU_ONLY_HR = 3.9492
MODAL_CPU_CORE_HR = 0.04716
MODAL_RAM_GIB_HR = 0.007992


def tpu_v6e_tiers(chips: int = 1) -> list[PriceTier]:
    if chips == 1:
        return list(TPU_V6E_1_TIERS)
    if chips == 4:
        return list(TPU_V6E_4_TIERS)
    return [
        PriceTier(
            f"tpu-v6e-{chips}",
            t.tier,
            round(t.hourly_usd * chips, 4),
            chips,
            f"GCP TPU v6e-{chips} {t.tier} (${t.hourly_usd:.3f} x {chips})",
        )
        for t in TPU_V6E_1_TIERS
    ]


def modal_container_hourly_usd(cpu_cores: int = 8, ram_gib: int = 64, gpus: int = 1) -> float:
    return gpus * MODAL_H100_GPU_ONLY_HR + cpu_cores * MODAL_CPU_CORE_HR + ram_gib * MODAL_RAM_GIB_HR


def modal_h100_tiers(cpu_cores: int = 8, ram_gib: int = 64, gpus: int = 1) -> list[PriceTier]:
    container_hr = modal_container_hourly_usd(cpu_cores, ram_gib, gpus)
    return [
        PriceTier(
            f"modal-h100-80g-{gpus}x",
            "GPU only",
            round(gpus * MODAL_H100_GPU_ONLY_HR, 4),
            gpus,
            f"Modal strict H100! list ($3.9492/GPU-h x {gpus})",
        ),
        PriceTier(
            f"modal-h100-80g-{gpus}x",
            f"Container ({cpu_cores}c/{ram_gib}G)",
            round(container_hr, 4),
            gpus,
            f"Modal strict H100! + {cpu_cores} vCPU + {ram_gib} GiB RAM",
        ),
    ]


def modal_h200_at_h100_price_tiers(cpu_cores: int = 8, ram_gib: int = 64, gpus: int = 1) -> list[PriceTier]:
    """Modal `gpu="H100"` transparently serves NVIDIA H200 billed at Modal H100 pricing."""
    container_hr = modal_container_hourly_usd(cpu_cores, ram_gib, gpus)
    return [
        PriceTier(
            f"modal-h200-at-h100-price-{gpus}x",
            "GPU only",
            round(gpus * MODAL_H100_GPU_ONLY_HR, 4),
            gpus,
            f'Modal gpu="H100" (served H200, billed at H100 rate $3.9492/GPU-h x {gpus})',
        ),
        PriceTier(
            f"modal-h200-at-h100-price-{gpus}x",
            f"Container ({cpu_cores}c/{ram_gib}G)",
            round(container_hr, 4),
            gpus,
            f'Modal gpu="H100" (served H200, billed at H100 rate + {cpu_cores} vCPU + {ram_gib} GiB RAM)',
        ),
    ]


def classify_hardware(result: dict) -> str:
    """Separate TPU v6e, strict Modal H100 80GB, and Modal H200-at-H100-price."""
    hw = result.get("hardware", {})
    cfg = result.get("config", {})
    backend = str(hw.get("backend", cfg.get("backend", ""))).lower()
    device_name = str(hw.get("device_name", "")).upper()
    if backend == "tpu" or "TPU" in device_name:
        return HW_TPU_V6E
    if backend == "cuda":
        if "H200" in device_name:
            return HW_MODAL_H200_AT_H100_PRICE
        if "H100" in device_name:
            return HW_MODAL_H100_STRICT
        return HW_CUDA_OTHER
    return backend or "unknown"


def classify_task(result: dict) -> str:
    """Identify workload task: 1-camera Robotics (`robotics_1cam`) vs 6-camera AV (`av_6cam`)."""
    explicit = result.get("task") or result.get("config", {}).get("task")
    if explicit:
        return str(explicit).lower()
    run_name = str(result.get("run_name", "")).lower()
    if "av6cam" in run_name or "av_6cam" in run_name or "_av_" in run_name:
        return TASK_AV_6CAM
    return TASK_ROBOTICS_1CAM


def infer_tpu_chips(result: dict) -> int:
    """Infer TPU chip count from hardware metadata, device_name, or run_name."""
    hw = result.get("hardware", {})
    if "chips" in hw and hw["chips"] is not None:
        return max(1, int(hw["chips"]))
    for text in (str(hw.get("device_name", "")), str(result.get("run_name", ""))):
        m = re.search(r"v\d+[a-z]*[-_](\d+)", text.lower())
        if m:
            return max(1, int(m.group(1)))
    return 1


def cost_per_1k_samples(hourly_usd: float, samples_per_sec: float) -> float:
    if samples_per_sec <= 0 or not math.isfinite(samples_per_sec):
        return float("nan")
    return hourly_usd / (samples_per_sec * 3600.0) * 1000.0


def projected_full_sft_cost(
    hourly_usd: float, samples_per_sec: float, total_samples: int = OFFICIAL_FULL_SFT_SAMPLES
) -> tuple[float, float]:
    """Return (hours, usd) to process `total_samples` (default: 2,000 steps x 1,024 = 2.048M)."""
    if samples_per_sec <= 0 or not math.isfinite(samples_per_sec):
        return float("nan"), float("nan")
    hours = total_samples / (samples_per_sec * 3600.0)
    return hours, hours * hourly_usd


def amortized_step_time_s(
    measured_gbs: int,
    steady_step_s: float,
    steady_opt_s: float,
    target_gbs: int = OFFICIAL_FULL_SFT_GBS,
    steady_non_opt_s: float | None = None,
) -> float:
    """Project one optimizer step wall time at `target_gbs` by amortizing `steady_opt_s`.

    Micro-batch work (forward + backward + data + per-microbatch sync) scales linearly with
    `target_gbs / measured_gbs`, while the optimizer update `steady_opt_s` runs once per global batch.
    When `steady_non_opt_s` (e.g. `steady_fwd_bwd_s + steady_data_s`) is provided, uses
    `max(steady_step_s - opt_s, steady_non_opt_s)` so median non-linearity cannot undercount
    per-sample compute time. At `target_gbs == measured_gbs`, returns `steady_step_s` exactly.
    """
    if measured_gbs <= 0 or target_gbs <= 0 or steady_step_s <= 0:
        return float("nan")
    if target_gbs == measured_gbs:
        return float(steady_step_s)
    opt_s = max(steady_opt_s, 0.0)
    non_opt_s = max(steady_step_s - opt_s, 0.0)
    if steady_non_opt_s is not None and math.isfinite(steady_non_opt_s) and steady_non_opt_s > non_opt_s:
        non_opt_s = float(steady_non_opt_s)
    return (target_gbs / measured_gbs) * non_opt_s + opt_s


def amortized_throughput_samples_per_s(
    measured_gbs: int,
    steady_step_s: float,
    steady_opt_s: float,
    target_gbs: int = OFFICIAL_FULL_SFT_GBS,
    steady_non_opt_s: float | None = None,
) -> float:
    """Project steady-state throughput (samples/s) at `target_gbs` with amortized optimizer time."""
    step_s = amortized_step_time_s(
        measured_gbs,
        steady_step_s,
        steady_opt_s,
        target_gbs=target_gbs,
        steady_non_opt_s=steady_non_opt_s,
    )
    if not math.isfinite(step_s) or step_s <= 0:
        return float("nan")
    return target_gbs / step_s
