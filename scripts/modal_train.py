"""Modal H100 runner for Alpamayo 2 Edge for Robotics SFT benchmark.

Usage:
    modal run scripts/modal_train.py --suite all
    modal run scripts/modal_train.py --suite smoke
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "alpamayo2-tpu-vs-h100"
MODEL_REPO = "nvidia/Alpamayo2-Edge-Robotics"
MODEL_REV = "633166207f038c0f2f986b98bb2237e081f07c0d"
A2E_ROBOTICS_REV = "43ad0a2734b3ffdf848ef3bb41ceb26019d3aaf8"
FLASH_ATTN_WHL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
    "flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name("alpamayo2-edge-cache", create_if_missing=True)
CACHE_MOUNT = "/cache"
MODEL_DIR = f"{CACHE_MOUNT}/Alpamayo2-Edge-Robotics"

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        "transformers==5.17.0",
        "accelerate>=1.12.0",
        "huggingface_hub[hf_transfer]>=1.0,<2",
        "safetensors>=0.8.0",
        "numpy>=2.0",
        "pillow>=11.0",
        "pyarrow>=18.0",
        "matplotlib>=3.9",
        FLASH_ATTN_WHL,
        f"alpamayo2-edge-robotics @ git+https://github.com/NVlabs/alpamayo2-edge-robotics.git@{A2E_ROBOTICS_REV}",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONPATH": "/repo/src"})
    .add_local_dir("src", remote_path="/repo/src")
)


def _ensure_model_downloaded() -> str:
    from huggingface_hub import snapshot_download

    model_path = Path(MODEL_DIR)
    if not (model_path / "config.json").is_file():
        print(f"Downloading {MODEL_REPO}@{MODEL_REV} to {MODEL_DIR}...", flush=True)
        snapshot_download(
            MODEL_REPO,
            revision=MODEL_REV,
            local_dir=MODEL_DIR,
            max_workers=16,
        )
        vol.commit()
    return MODEL_DIR


@app.function(
    image=image,
    gpu="H100",
    cpu=8.0,
    memory=65536,
    timeout=3600,
    volumes={CACHE_MOUNT: vol},
)
def run_h100_benchmarks(configs: list[dict]) -> list[dict]:
    import torch

    from a2e_bench.trainer import parse_args, run_benchmark

    model_dir = _ensure_model_downloaded()
    # Verify dense vs packed_flash numerical equivalence on the first batch before benchmarking
    from a2e_bench.dataset import FixedShapeCollator, RoboticsSampleDataset, generate_prepared_dataset
    from a2e_bench.dense_forward import dense_flow_matching_loss, draw_flow, freeze_unreached_parameters
    from a2e_bench.trainer import move_batch_to_device, packed_forward_loss, restore_rotary_buffers_fp32
    from alpamayo2_edge_robotics.models.alpamayo2_edge_robotics import Alpamayo2EdgeRobotics
    from alpamayo2_edge_robotics.processor import Alpamayo2EdgeRoboticsProcessor

    data_dir = generate_prepared_dataset("/tmp/a2e_synth_data", num_episodes=32, rows_per_episode=24, seed=43)
    ds = RoboticsSampleDataset(data_dir, last_row_extra_copies=5, full_history_only=True)
    m_check = Alpamayo2EdgeRobotics.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
    freeze_unreached_parameters(m_check)
    m_check.to("cuda", dtype=torch.bfloat16)
    restore_rotary_buffers_fp32(m_check)
    m_check.eval()
    proc = Alpamayo2EdgeRoboticsProcessor(model_dir)
    col = FixedShapeCollator(proc, m_check.config, "indoor", pad_to_len=2048, precompute_static_indices=True, vlm_model_for_rope=m_check.vlm.model)
    raw = col([ds[0], ds[1]])
    b_dev = move_batch_to_device(raw, torch.device("cuda"))
    am = torch.tensor(m_check.config.action_mean, dtype=torch.float32, device="cuda")
    astd = torch.tensor(m_check.config.action_std, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        g1 = torch.Generator().manual_seed(123)
        l_dense = dense_flow_matching_loss(m_check, b_dev, flow_generator=g1, action_mean=am, action_std=astd)
        g2 = torch.Generator().manual_seed(123)
        l_packed = packed_forward_loss(m_check, b_dev, am, astd, flow_generator=g2)
    diff = float((l_dense - l_packed).abs().cpu())
    print(f"[PARITY CHECK] dense={float(l_dense):.6f} packed={float(l_packed):.6f} abs_diff={diff:.6e}", flush=True)
    del m_check, b_dev, raw, col, proc
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    results = []
    for cfg in configs:
        argv = [
            "--run-name", cfg["run_name"],
            "--backend", "cuda",
            "--mode", cfg["mode"],
            "--optimizer", cfg["optimizer"],
            "--model-dir", model_dir,
            "--data-dir", "/tmp/a2e_synth_data",
            "--micro-batch-size", str(cfg["micro_batch_size"]),
            "--global-batch-size", str(cfg["global_batch_size"]),
            "--steps", str(cfg["steps"]),
            "--bench-warmup-steps", str(cfg.get("bench_warmup_steps", 2)),
            "--pad-to-len", str(cfg.get("pad_to_len", 2048)),
            "--num-workers", "0",
        ]
        if cfg.get("grad_ckpt"):
            argv.append("--grad-ckpt")
        if cfg.get("prebatch", True):
            argv.append("--prebatch")
        args = parse_args(argv)
        res = run_benchmark(args)
        res["parity_check"] = {"dense_loss": float(l_dense), "packed_loss": float(l_packed), "abs_diff": diff}
        results.append(res)
        gc.collect()
        torch.cuda.empty_cache()
    return results


@app.function(
    image=image,
    gpu="H100!",
    cpu=8.0,
    memory=65536,
    timeout=3600,
    volumes={CACHE_MOUNT: vol},
)
def run_strict_h100_benchmarks(configs: list[dict]) -> list[dict]:
    return run_h100_benchmarks.local(configs)


@app.local_entrypoint()
def main(suite: str = "all", out_dir: str = "results", strict_h100: bool = False) -> None:
    if suite == "strict_h100":
        strict_h100 = True
        configs = [
            {
                "run_name": "h100_80g_dense_sdpa_pad1408_mb4_gbs16",
                "mode": "dense",
                "optimizer": "device_adamw",
                "grad_ckpt": False,
                "micro_batch_size": 4,
                "global_batch_size": 16,
                "steps": 12,
                "bench_warmup_steps": 2,
                "pad_to_len": 1408,
                "prebatch": True,
            },
            {
                "run_name": "h100_80g_packed_flash_mb4_gbs16",
                "mode": "packed_flash",
                "optimizer": "device_adamw",
                "grad_ckpt": False,
                "micro_batch_size": 4,
                "global_batch_size": 16,
                "steps": 12,
                "bench_warmup_steps": 2,
                "pad_to_len": 1408,
                "prebatch": True,
            },
            {
                "run_name": "h100_80g_packed_flash_mb4_gbs64",
                "mode": "packed_flash",
                "optimizer": "device_adamw",
                "grad_ckpt": False,
                "micro_batch_size": 4,
                "global_batch_size": 64,
                "steps": 5,
                "bench_warmup_steps": 1,
                "pad_to_len": 1408,
                "prebatch": True,
            },
        ]
    elif suite == "smoke":
        configs = [
            {
                "run_name": "h100_dense_sdpa_mb4",
                "mode": "dense",
                "optimizer": "device_adamw",
                "grad_ckpt": False,
                "micro_batch_size": 4,
                "global_batch_size": 16,
                "steps": 6,
                "bench_warmup_steps": 2,
                "prebatch": True,
            }
        ]
    else:
        configs = [
            # 1. Exact parity with TPU v6e: dense SDPA, same fixed pad_to_len=2048, GBS=16
            {
                "run_name": "h100_dense_sdpa_mb4_gbs16",
                "mode": "dense",
                "optimizer": "device_adamw",
                "grad_ckpt": False,
                "micro_batch_size": 4,
                "global_batch_size": 16,
                "steps": 12,
                "bench_warmup_steps": 2,
                "pad_to_len": 2048,
                "prebatch": True,
            },
            # 2. Official NVlabs packed FlashAttention-2, MB=4 (official default per-GPU batch size)
            {
                "run_name": "h100_packed_flash_mb4_gbs16",
                "mode": "packed_flash",
                "optimizer": "device_adamw",
                "grad_ckpt": False,
                "micro_batch_size": 4,
                "global_batch_size": 16,
                "steps": 12,
                "bench_warmup_steps": 2,
                "pad_to_len": 2048,
                "prebatch": True,
            },
            # 3. Dense SDPA + grad_ckpt, MB=8 (max single-H100 batch size check)
            {
                "run_name": "h100_dense_sdpa_mb8_gc_gbs16",
                "mode": "dense",
                "optimizer": "device_adamw",
                "grad_ckpt": True,
                "micro_batch_size": 8,
                "global_batch_size": 16,
                "steps": 12,
                "bench_warmup_steps": 2,
                "pad_to_len": 2048,
                "prebatch": True,
            },
        ]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fn = run_strict_h100_benchmarks if strict_h100 else run_h100_benchmarks
    results = fn.remote(configs)
    for res in results:
        path = out / f"{res['run_name']}.json"
        path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        s = res["summary"]
        print(
            f"[SAVED] {path}: steady={s['steady_samples_per_s']:.2f} samp/s "
            f"(step={s['steady_median_step_s']:.2f}s, loss {s['initial_loss']:.4f}->{s['final_loss']:.4f})"
        )
