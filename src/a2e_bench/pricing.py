"""Pricing tables and cost projections for GCP Cloud TPU v6e vs Modal H100.

Prices match Google Cloud TPU list pricing (us-east1 / us-east5 / europe-west4, Nov 2026)
and Modal H100 pricing, matching the methodology in ykirpichev/tpu-vs-h100-llm-bench.
"""

from __future__ import annotations

from dataclasses import dataclass

# Reference full SFT run from NVlabs/alpamayo-recipes (sft_indoor.yaml):
# 2,000 optimizer updates x 1,024 samples/update = 2,048,000 sample-passes.
OFFICIAL_FULL_SFT_SAMPLES = 2000 * 1024  # 2,048,000 samples


@dataclass(frozen=True)
class PriceTier:
    platform: str
    tier: str
    hourly_usd: float
    chips: int
    source: str


TPU_V6E_1_TIERS = [
    PriceTier("tpu-v6e-1", "Spot", 0.671, 1, "GCP TPU v6e Spot us-east1 ($0.671/chip-h)"),
    PriceTier("tpu-v6e-1", "Flex-start / DWS", 1.350, 1, "GCP DWS Flex-start ($1.35/chip-h)"),
    PriceTier("tpu-v6e-1", "3-year CUD", 1.220, 1, "GCP 3y CUD us-east1/us-east5 ($1.22/chip-h)"),
    PriceTier("tpu-v6e-1", "1-year CUD", 1.890, 1, "GCP 1y CUD us-east1/us-east5 ($1.89/chip-h)"),
    PriceTier("tpu-v6e-1", "On-demand", 2.700, 1, "GCP TPU v6e On-demand us-east1 ($2.70/chip-h)"),
]

TPU_V6E_4_TIERS = [
    PriceTier("tpu-v6e-4", "Spot", 2.684, 4, "GCP TPU v6e-4 Spot ($0.671 x 4)"),
    PriceTier("tpu-v6e-4", "Flex-start / DWS", 5.400, 4, "GCP DWS Flex-start ($1.35 x 4)"),
    PriceTier("tpu-v6e-4", "3-year CUD", 4.880, 4, "GCP 3y CUD ($1.22 x 4)"),
    PriceTier("tpu-v6e-4", "1-year CUD", 7.560, 4, "GCP 1y CUD ($1.89 x 4)"),
    PriceTier("tpu-v6e-4", "On-demand", 10.800, 4, "GCP TPU v6e-4 On-demand ($2.70 x 4)"),
]

# Modal H100 pricing:
# GPU: $0.001097/s = $3.9492/hr
# CPU: $0.0000131/core-s = $0.04716/core-hr
# RAM: $0.00000222/GiB-s = $0.007992/GiB-hr
# Example 8-core, 64 GiB RAM container: $3.9492 + 8*0.04716 + 64*0.007992 = $4.838/hr
MODAL_H100_GPU_ONLY_HR = 3.9492
MODAL_CPU_CORE_HR = 0.04716
MODAL_RAM_GIB_HR = 0.007992


def modal_container_hourly_usd(cpu_cores: int = 8, ram_gib: int = 64, gpus: int = 1) -> float:
    return gpus * MODAL_H100_GPU_ONLY_HR + cpu_cores * MODAL_CPU_CORE_HR + ram_gib * MODAL_RAM_GIB_HR


def modal_h100_tiers(cpu_cores: int = 8, ram_gib: int = 64, gpus: int = 1) -> list[PriceTier]:
    container_hr = modal_container_hourly_usd(cpu_cores, ram_gib, gpus)
    return [
        PriceTier(
            f"modal-h100-{gpus}x",
            "GPU only",
            round(gpus * MODAL_H100_GPU_ONLY_HR, 4),
            gpus,
            f"Modal H100 list ($3.9492/GPU-h x {gpus})",
        ),
        PriceTier(
            f"modal-h100-{gpus}x",
            f"Container ({cpu_cores}c/{ram_gib}G)",
            round(container_hr, 4),
            gpus,
            f"Modal H100 + {cpu_cores} vCPU + {ram_gib} GiB RAM",
        ),
    ]


def cost_per_1k_samples(hourly_usd: float, samples_per_sec: float) -> float:
    if samples_per_sec <= 0:
        return float("nan")
    return hourly_usd / (samples_per_sec * 3600.0) * 1000.0


def projected_full_sft_cost(
    hourly_usd: float, samples_per_sec: float, total_samples: int = OFFICIAL_FULL_SFT_SAMPLES
) -> tuple[float, float]:
    """Return (hours, usd) to process `total_samples` (default: 2,000 steps x 1,024 = 2.048M)."""
    if samples_per_sec <= 0:
        return float("nan"), float("nan")
    hours = total_samples / (samples_per_sec * 3600.0)
    return hours, hours * hourly_usd
