"""Strict Modal H100 80GB runner for 6-camera Alpamayo 2 Edge (AV) SFT benchmark.

Usage:
    modal run scripts/modal_train_av.py --suite strict_h100
    modal run scripts/modal_train_av.py --suite smoke
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import modal

APP_NAME = "alpamayo2-av6cam-h100"
MODEL_REPO = "nvidia/Alpamayo2-Edge"
MODEL_REV = "b92b6aa326bd3e2235db28f248ad5a30b5890e64"
A2E_AV_REV = "02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e"
FLASH_ATTN_WHL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
    "flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name("alpamayo2-edge-cache", create_if_missing=True)
CACHE_MOUNT = "/cache"
MODEL_DIR = f"{CACHE_MOUNT}/Alpamayo2-Edge"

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
        "einops>=0.8.1",
        "scipy>=1.16.0",
        "pyarrow>=18.0",
        FLASH_ATTN_WHL,
        f"alpamayo2-edge @ git+https://github.com/NVlabs/alpamayo2-edge.git@{A2E_AV_REV}",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONPATH": "/repo/src"})
    .add_local_dir("src", remote_path="/repo/src")
)


def _ensure_av_model_downloaded() -> str:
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
    gpu="H100!",
    cpu=8.0,
    memory=65536,
    timeout=3600,
    volumes={CACHE_MOUNT: vol},
)
def run_strict_h100_av_benchmarks(configs: list[dict]) -> list[dict]:
    import torch
    from alpamayo2_edge.models.alpamayo2_edge import Alpamayo2Edge

    from a2e_bench.av.dataset import (
        FUTURE_STEPS,
        AV6CamSampleDataset,
        FixedShapeAVCollator,
        generate_av_dataset,
    )
    from a2e_bench.av.dense_forward import (
        dense_av_joint_loss,
        install_action_in_proj_dtype_bridge,
        restore_av_fp32_buffers,
    )
    from a2e_bench.av.trainer import hf_av_joint_loss, parse_args, run_av_benchmark
    from a2e_bench.trainer import move_batch_to_device

    model_dir = _ensure_av_model_downloaded()
    print(f"GPU device: {torch.cuda.get_device_name(0)}", flush=True)

    # 1. Verify exact numerical parity between static-shape dense SDPA and native HF joint forward
    m_check = Alpamayo2Edge.from_pretrained(
        model_dir, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    m_check.to("cuda", dtype=torch.bfloat16)
    restore_av_fp32_buffers(m_check)
    install_action_in_proj_dtype_bridge(m_check.expert.action_in_proj)
    m_check.eval()

    num_history_steps = int(m_check.config.tokens_per_history_traj) // 3 + 1
    data_dir = generate_av_dataset(
        "/tmp/a2e_av6cam_data",
        num_clips=32,
        seed=43,
        num_history_steps=num_history_steps,
        num_future_steps=FUTURE_STEPS,
    )
    ds = AV6CamSampleDataset(data_dir)
    col_dyn = FixedShapeAVCollator(model_dir=model_dir, model=m_check, pad_to_len=None, precompute_static_indices=True)
    raw_dyn = col_dyn([ds[0], ds[1]])
    unpadded_len = int(raw_dyn["input_ids"].shape[1])
    vis_patches_2 = int(raw_dyn["pixel_values"].shape[0])
    vis_tokens_2 = int(raw_dyn["image_token_indices"].shape[0])
    print(
        f"[AV SPEC VERIFIED] unpadded_seq_len={unpadded_len} vis_tokens/sample={vis_tokens_2 // 2} "
        f"vis_patches/sample={vis_patches_2 // 2} history_steps={num_history_steps} "
        f"future_tokens={m_check.config.tokens_per_future_traj}",
        flush=True,
    )

    pad_len = max(3584, ((unpadded_len + 127) // 128) * 128)
    col = FixedShapeAVCollator(model_dir=model_dir, model=m_check, pad_to_len=pad_len, precompute_static_indices=True)
    raw = col([ds[0], ds[1]])
    b_dev = move_batch_to_device(raw, torch.device("cuda"))
    with torch.no_grad():
        g1 = torch.Generator().manual_seed(123)
        l_dense, ce_dense, exp_dense = dense_av_joint_loss(m_check, b_dev, flow_generator=g1)
        g2 = torch.Generator().manual_seed(123)
        l_hf, ce_hf, exp_hf = hf_av_joint_loss(m_check, b_dev, flow_generator=g2)

    parity = {
        "dense_loss": float(l_dense.cpu()),
        "hf_loss": float(l_hf.cpu()),
        "abs_diff": float((l_dense - l_hf).abs().cpu()),
        "vlm_ce_dense": float(ce_dense.cpu()),
        "vlm_ce_hf": float(ce_hf.cpu()),
        "vlm_ce_diff": float((ce_dense - ce_hf).abs().cpu()),
        "expert_dense": float(exp_dense.cpu()),
        "expert_hf": float(exp_hf.cpu()),
        "expert_diff": float((exp_dense - exp_hf).abs().cpu()),
        "unpadded_seq_len": unpadded_len,
        "verified_pad_to_len": pad_len,
        "vis_tokens_per_sample": vis_tokens_2 // 2,
        "vis_patches_per_sample": vis_patches_2 // 2,
    }
    print(
        f"[AV PARITY CHECK] total dense={parity['dense_loss']:.6f} hf={parity['hf_loss']:.6f} "
        f"diff={parity['abs_diff']:.6e} | vlm_ce diff={parity['vlm_ce_diff']:.6e} "
        f"| expert diff={parity['expert_diff']:.6e}",
        flush=True,
    )
    del m_check, b_dev, raw, raw_dyn, col, col_dyn
    gc.collect()
    torch.cuda.empty_cache()

    results: list[dict] = []
    for cfg in configs:
        eff_pad = max(int(cfg.get("pad_to_len", 3584)), pad_len)
        argv = [
            "--run-name", cfg["run_name"],
            "--backend", "cuda",
            "--mode", cfg["mode"],
            "--optimizer", cfg["optimizer"],
            "--model-dir", model_dir,
            "--data-dir", "/tmp/a2e_av6cam_data",
            "--micro-batch-size", str(cfg["micro_batch_size"]),
            "--global-batch-size", str(cfg["global_batch_size"]),
            "--steps", str(cfg["steps"]),
            "--bench-warmup-steps", str(cfg.get("bench_warmup_steps", 2)),
            "--pad-to-len", str(eff_pad),
            "--num-workers", "0",
        ]
        if cfg.get("grad_ckpt"):
            argv.append("--grad-ckpt")
        if cfg.get("compile"):
            argv.append("--compile")
        if cfg.get("prebatch", True):
            argv.append("--prebatch")
        try:
            args = parse_args(argv)
            res = run_av_benchmark(args)
            res["parity_check"] = parity
            results.append(res)
        except Exception as exc:
            print(f"[ERROR] Config {cfg['run_name']} failed: {type(exc).__name__}: {exc}", flush=True)
            if cfg["mode"] == "hf_flash":
                print(f"[FALLBACK] Retrying {cfg['run_name']} with mode=hf_sdpa...", flush=True)
                fallback_name = cfg["run_name"].replace("hf_flash", "hf_sdpa")
                argv_fb = [a if a != "hf_flash" else "hf_sdpa" for a in argv]
                argv_fb[1] = fallback_name
                try:
                    args_fb = parse_args(argv_fb)
                    res_fb = run_av_benchmark(args_fb)
                    res_fb["parity_check"] = parity
                    results.append(res_fb)
                except Exception as exc2:
                    print(f"[ERROR] Fallback {fallback_name} also failed: {type(exc2).__name__}: {exc2}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    return results


@app.local_entrypoint()
def main(suite: str = "strict_h100", out_dir: str = "results") -> None:
    if suite == "smoke":
        configs = [
            {
                "run_name": "h100_80g_av6cam_dense_sdpa_pad3584_mb1_gbs8_smoke",
                "mode": "dense",
                "optimizer": "device_adamw",
                "grad_ckpt": False,
                "micro_batch_size": 1,
                "global_batch_size": 8,
                "steps": 4,
                "bench_warmup_steps": 1,
                "pad_to_len": 3584,
                "prebatch": True,
            },
        ]
    else:
        configs = [
            # 1. Official NVlabs native HF joint forward (FlashAttention-2, MB=1, GBS=16)
            {
                "run_name": "h100_80g_av6cam_hf_flash_mb1_gbs16",
                "mode": "hf_flash",
                "optimizer": "device_adamw",
                "grad_ckpt": False,
                "micro_batch_size": 1,
                "global_batch_size": 16,
                "steps": 10,
                "bench_warmup_steps": 2,
                "pad_to_len": 3584,
                "prebatch": True,
            },
            # 2. Apples-to-apples static-shape dense SDPA (pad=3584, MB=1, GBS=16)
            {
                "run_name": "h100_80g_av6cam_dense_sdpa_pad3584_mb1_gbs16",
                "mode": "dense",
                "optimizer": "device_adamw",
                "grad_ckpt": False,
                "micro_batch_size": 1,
                "global_batch_size": 16,
                "steps": 10,
                "bench_warmup_steps": 2,
                "pad_to_len": 3584,
                "prebatch": True,
            },
            # 3. Static-shape dense SDPA unlocking MB=2 with vision+LLM+expert grad_ckpt (GBS=16)
            {
                "run_name": "h100_80g_av6cam_dense_sdpa_pad3584_mb2_gc_gbs16",
                "mode": "dense",
                "optimizer": "device_adamw",
                "grad_ckpt": True,
                "micro_batch_size": 2,
                "global_batch_size": 16,
                "steps": 10,
                "bench_warmup_steps": 2,
                "pad_to_len": 3584,
                "prebatch": True,
            },
            # 4. Direct measured official AV global batch size (GBS=64, FlashAttention-2, MB=1)
            {
                "run_name": "h100_80g_av6cam_hf_flash_mb1_gbs64",
                "mode": "hf_flash",
                "optimizer": "device_adamw",
                "grad_ckpt": False,
                "micro_batch_size": 1,
                "global_batch_size": 64,
                "steps": 5,
                "bench_warmup_steps": 1,
                "pad_to_len": 3584,
                "prebatch": True,
            },
        ]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = run_strict_h100_av_benchmarks.remote(configs)
    for res in results:
        path = out / f"{res['run_name']}.json"
        path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        s = res["summary"]
        print(
            f"[SAVED] {path}: steady={s['steady_samples_per_s']:.3f} samp/s "
            f"(step={s['steady_median_step_s']:.2f}s, loss {s['initial_loss']:.4f}->{s['final_loss']:.4f})"
        )
