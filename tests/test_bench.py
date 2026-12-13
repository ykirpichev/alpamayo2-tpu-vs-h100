"""Unit tests for procedural robotics dataset, pricing math, hardware classification, and report/plot analysis."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from a2e_bench.analyze import (
    format_cost_ratio,
    group_results,
    group_results_by_task,
    load_results,
    plot_io_examples,
    plot_results,
    render_report,
    run_amortized_sps,
    run_measured_sps,
)
from a2e_bench.dataset import (
    RoboticsSampleDataset,
    generate_prepared_dataset,
    waypoints_from_planar,
)
from a2e_bench.pricing import (
    HW_CUDA_OTHER,
    HW_MODAL_H100_STRICT,
    HW_MODAL_H200_AT_H100_PRICE,
    HW_TPU_V6E,
    OFFICIAL_FULL_SFT_GBS,
    OFFICIAL_FULL_SFT_SAMPLES,
    TASK_AV_6CAM,
    TASK_ROBOTICS_1CAM,
    TPU_V6E_1_TIERS,
    TPU_V6E_4_TIERS,
    amortized_step_time_s,
    amortized_throughput_samples_per_s,
    classify_hardware,
    classify_task,
    cost_per_1k_samples,
    infer_tpu_chips,
    modal_container_hourly_usd,
    modal_h100_tiers,
    modal_h200_at_h100_price_tiers,
    projected_full_sft_cost,
    tpu_v6e_tiers,
)


def _make_fake_run(
    run_name: str,
    backend: str,
    device_name: str,
    mode: str,
    optimizer: str,
    mb: int,
    gbs: int,
    step_s: float,
    fb_s: float,
    opt_s: float,
    data_s: float = 0.03,
    grad_ckpt: bool = False,
    pad_to_len: int | None = 1408,
    parity_check: dict | None = None,
) -> dict:
    sps = gbs / step_s
    steps = [
        {
            "step": i,
            "loss": round(1.0 - 0.1 * i, 4),
            "grad_norm": 10.0,
            "lr": 1e-5,
            "step_s": step_s,
            "data_s": data_s,
            "fwd_bwd_s": fb_s,
            "opt_s": opt_s,
            "samples_per_s": round(sps, 4),
        }
        for i in range(4)
    ]
    res = {
        "run_name": run_name,
        "model": "nvidia/Alpamayo2-Edge-Robotics",
        "model_revision": "633166207f038c0f2f986b98bb2237e081f07c0d",
        "hardware": {
            "backend": backend,
            "hostname": "test-host",
            "torch_version": "2.8.0",
            "device_name": device_name,
        },
        "config": {
            "backend": backend,
            "mode": mode,
            "optimizer": optimizer,
            "grad_ckpt": grad_ckpt,
            "compile": False,
            "micro_batch_size": mb,
            "grad_accum": gbs // mb,
            "global_batch_size": gbs,
            "steps": len(steps),
            "bench_warmup_steps": 1,
            "pad_to_len": pad_to_len if mode == "dense" else None,
            "trainable_params": 2319523059,
            "total_params": 2634369779,
            "frozen_tensors": 16,
        },
        "summary": {
            "model_load_s": 2.0,
            "first_step_s": step_s * 2.0,
            "steady_median_step_s": step_s,
            "steady_mean_step_s": step_s,
            "steady_fwd_bwd_s": fb_s,
            "steady_opt_s": opt_s,
            "steady_data_s": data_s,
            "steady_samples_per_s": round(sps, 4),
            "steady_ms_per_sample": round(1000.0 / sps, 2),
            "initial_loss": steps[0]["loss"],
            "final_loss": steps[-1]["loss"],
            "total_wall_s": step_s * len(steps),
        },
        "steps": steps,
    }
    if backend == "cuda":
        res["hardware"]["peak_mem_allocated_gib"] = 66.0
        res["hardware"]["peak_mem_reserved_gib"] = 72.5
    if parity_check is not None:
        res["parity_check"] = parity_check
    return res


def test_waypoints_straight_and_stop():
    x = np.arange(12, dtype=np.float64) * 0.25
    y = np.zeros(12, dtype=np.float64)
    yaw = np.zeros(12, dtype=np.float64)
    wp0 = waypoints_from_planar(x, y, yaw, 0)
    assert wp0.shape == (8, 3)
    np.testing.assert_allclose(wp0[:, 0], np.arange(1, 9) * 0.25, atol=1e-5)
    np.testing.assert_allclose(wp0[:, 1:], 0.0, atol=1e-5)
    # Last row is all zeros (stop)
    wp_last = waypoints_from_planar(x, y, yaw, 11)
    np.testing.assert_allclose(wp_last, 0.0, atol=1e-6)


def test_generate_and_load_dataset(tmp_path: Path):
    out = generate_prepared_dataset(tmp_path / "prep", num_episodes=4, rows_per_episode=12, width=160, height=90)
    ds = RoboticsSampleDataset(out, last_row_extra_copies=5, full_history_only=True)
    # Rows 7..11 (5 rows) + 5 extra stop copies = 10 samples per episode * 4 = 40
    assert len(ds) == 40
    sample = ds[0]
    assert len(sample["frames"]) == 8
    assert sample["frames"][0].shape == (90, 160, 3)
    assert sample["waypoints"].shape == (8, 3)


def test_pricing_tiers_and_math():
    c = cost_per_1k_samples(3.6, 1.0)
    assert pytest.approx(c, rel=1e-6) == 1.0
    assert math.isnan(cost_per_1k_samples(3.6, 0.0))

    hrs, usd = projected_full_sft_cost(2.70, 10.0, total_samples=36000)
    assert pytest.approx(hrs, rel=1e-6) == 1.0
    assert pytest.approx(usd, rel=1e-6) == 2.70
    assert OFFICIAL_FULL_SFT_GBS == 1024
    assert OFFICIAL_FULL_SFT_SAMPLES == 2048000

    # Verify all 5 TPU v6e-1 tiers
    tpu_map = {t.tier: t.hourly_usd for t in TPU_V6E_1_TIERS}
    assert tpu_map == {
        "Spot": 0.671,
        "3-year CUD": 1.220,
        "Flex-start / DWS": 1.350,
        "1-year CUD": 1.890,
        "On-demand": 2.700,
    }
    assert len(TPU_V6E_4_TIERS) == 5
    assert pytest.approx(tpu_v6e_tiers(4)[0].hourly_usd, rel=1e-6) == 2.684
    assert pytest.approx(tpu_v6e_tiers(8)[0].hourly_usd, rel=1e-6) == 0.671 * 8

    # Verify Modal H100 vs Modal H200-at-H100-price tiers share billing rates but distinct platforms
    ctr_hr = modal_container_hourly_usd(8, 64, 1)
    assert pytest.approx(ctr_hr, abs=1e-6) == 4.837968
    h100_t = modal_h100_tiers(8, 64, 1)
    h200_t = modal_h200_at_h100_price_tiers(8, 64, 1)
    assert h100_t[0].hourly_usd == pytest.approx(3.9492)
    assert h100_t[1].hourly_usd == pytest.approx(4.8380)
    assert h200_t[0].hourly_usd == h100_t[0].hourly_usd
    assert h200_t[1].hourly_usd == h100_t[1].hourly_usd
    assert h100_t[0].platform != h200_t[0].platform


def test_amortized_throughput_math():
    # Identity at target_gbs == measured_gbs
    assert amortized_step_time_s(16, 10.0, 4.0, target_gbs=16) == pytest.approx(10.0)
    assert amortized_throughput_samples_per_s(16, 10.0, 4.0, target_gbs=16) == pytest.approx(1.6)

    # GBS=16 -> GBS=1024 (64x): non_opt=6.0s -> 64*6.0 + 4.0 = 388.0s -> 1024/388.0 samp/s
    proj_step = amortized_step_time_s(16, 10.0, 4.0, target_gbs=1024)
    assert proj_step == pytest.approx(388.0)
    proj_sps = amortized_throughput_samples_per_s(16, 10.0, 4.0, target_gbs=1024)
    assert proj_sps == pytest.approx(1024.0 / 388.0)

    # Zero optimizer time yields unchanged throughput
    assert amortized_throughput_samples_per_s(16, 2.0, 0.0, target_gbs=1024) == pytest.approx(8.0)

    # Invalid inputs yield NaN
    assert math.isnan(amortized_throughput_samples_per_s(0, 2.0, 0.1, target_gbs=1024))
    assert math.isnan(amortized_throughput_samples_per_s(16, 0.0, 0.1, target_gbs=1024))


def test_hardware_classification_and_chips():
    r_h100 = _make_fake_run("h100_80g", "cuda", "NVIDIA H100 80GB HBM3", "packed_flash", "device_adamw", 4, 16, 1.6, 1.5, 0.06)
    r_h200 = _make_fake_run("h100_auto", "cuda", "NVIDIA H200", "packed_flash", "device_adamw", 4, 16, 1.58, 1.49, 0.057)
    r_tpu1 = _make_fake_run("tpu_v6e1_run", "tpu", "Cloud TPU v6e-1", "dense", "host_adamw", 4, 16, 6.0, 2.5, 3.4)
    r_tpu4 = _make_fake_run("tpu_v6e4_run", "tpu", "Cloud TPU v6e-4", "dense", "host_adamw", 4, 64, 6.0, 2.5, 3.4)
    r_a100 = _make_fake_run("a100_run", "cuda", "NVIDIA A100-SXM4-80GB", "dense", "device_adamw", 4, 16, 3.0, 2.9, 0.07)

    assert classify_hardware(r_h100) == HW_MODAL_H100_STRICT
    assert classify_hardware(r_h200) == HW_MODAL_H200_AT_H100_PRICE
    assert classify_hardware(r_tpu1) == HW_TPU_V6E
    assert classify_hardware(r_a100) == HW_CUDA_OTHER
    assert infer_tpu_chips(r_tpu1) == 1
    assert infer_tpu_chips(r_tpu4) == 4


def test_format_cost_ratio():
    assert format_cost_ratio(0.05, 0.10) == "0.50x (50% cheaper)"
    assert format_cost_ratio(0.15, 0.10) == "1.50x (50% costlier)"
    assert format_cost_ratio(0.10, 0.10) == "1.00x (parity)"


def test_analyze_report_and_plots_end_to_end(tmp_path: Path):
    runs = [
        _make_fake_run(
            "tpu_v6e1_dense_mb4_gc_gbs16",
            "tpu",
            "Cloud TPU v6e-1",
            "dense",
            "host_adamw",
            mb=4,
            gbs=16,
            step_s=8.0,
            fb_s=3.5,
            opt_s=4.4,
            grad_ckpt=True,
        ),
        _make_fake_run(
            "tpu_v6e1_dense_mb4_gc_gbs64",
            "tpu",
            "Cloud TPU v6e-1",
            "dense",
            "host_adamw",
            mb=4,
            gbs=64,
            step_s=18.8,
            fb_s=14.1,
            opt_s=4.4,
            grad_ckpt=True,
        ),
        _make_fake_run(
            "h100_80g_packed_flash_mb4_gbs16",
            "cuda",
            "NVIDIA H100 80GB HBM3",
            "packed_flash",
            "device_adamw",
            mb=4,
            gbs=16,
            step_s=1.60,
            fb_s=1.50,
            opt_s=0.06,
            parity_check={"dense_loss": 0.0117, "packed_loss": 0.0107, "abs_diff": 0.0010},
        ),
        _make_fake_run(
            "h100_80g_dense_sdpa_pad1408_mb4_gbs16",
            "cuda",
            "NVIDIA H100 80GB HBM3",
            "dense",
            "device_adamw",
            mb=4,
            gbs=16,
            step_s=1.86,
            fb_s=1.77,
            opt_s=0.06,
        ),
        _make_fake_run(
            "h100_packed_flash_mb4_gbs16",
            "cuda",
            "NVIDIA H200",
            "packed_flash",
            "device_adamw",
            mb=4,
            gbs=16,
            step_s=1.585,
            fb_s=1.495,
            opt_s=0.0565,
            parity_check={"dense_loss": 0.0328, "packed_loss": 0.0349, "abs_diff": 0.00205},
        ),
    ]
    for r in runs:
        (tmp_path / f"{r['run_name']}.json").write_text(json.dumps(r), encoding="utf-8")

    loaded = load_results(tmp_path)
    assert len(loaded) == 5
    grouped = group_results(loaded)
    assert len(grouped[HW_TPU_V6E]) == 2
    assert len(grouped[HW_MODAL_H100_STRICT]) == 2
    assert len(grouped[HW_MODAL_H200_AT_H100_PRICE]) == 1

    # Check raw vs amortized throughput are distinct for host_adamw TPU run
    tpu_gbs16 = next(r for r in loaded if r["run_name"] == "tpu_v6e1_dense_mb4_gc_gbs16")
    assert run_measured_sps(tpu_gbs16) == pytest.approx(2.0)
    assert run_amortized_sps(tpu_gbs16) > 4.0

    md = render_report(loaded)
    # Hardware separation & transparency
    assert "Modal H100 80GB (strict)" in md
    assert "Modal H200 (H100 price)" in md
    assert "transparently served **`NVIDIA H200`**" in md
    # All 5 TPU pricing tiers present
    for tier in ("Spot", "3-year CUD", "Flex-start / DWS", "1-year CUD", "On-demand"):
        assert tier in md
    # Both Raw Measured and Projected Full SFT sections present
    assert "Cost Comparison — Raw Measured Steady-State Throughput" in md
    assert "Cost Comparison — Projected Full SFT (`GBS=1024`, Amortized Optimizer)" in md
    assert "Empirical Amortization Sanity Check" in md

    # Charts generate cleanly
    plot_results(loaded, tmp_path)
    for png in ("loss_curves.png", "cost_comparison.png"):
        p = tmp_path / png
        assert p.is_file()
        assert p.stat().st_size > 10_000
        # Valid PNG header
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_conservative_non_opt_amortization():
    # When median(step_s) - median(opt_s) < median(fb) + median(data) due to median non-linearity,
    # steady_non_opt_s prevents undercounting per-sample compute.
    step_s = 14.8491
    opt_s = 7.4901
    non_opt_s = 7.3845 + 0.1036  # 7.4881 > 7.3590
    proj_step = amortized_step_time_s(16, step_s, opt_s, target_gbs=1024, steady_non_opt_s=non_opt_s)
    assert proj_step == pytest.approx(64 * non_opt_s + opt_s)
    # At target_gbs == measured_gbs, returns exact measured step_s
    assert amortized_step_time_s(16, step_s, opt_s, target_gbs=16, steady_non_opt_s=non_opt_s) == pytest.approx(step_s)


def test_multitask_robotics_and_av6cam(tmp_path: Path):
    r_rob_tpu = _make_fake_run("tpu_v6e1_dense_mb4_gc_gbs16", "tpu", "Cloud TPU v6e-1", "dense", "host_adamw", 4, 16, 8.0, 3.5, 4.4, grad_ckpt=True)
    r_rob_h100 = _make_fake_run("h100_80g_packed_flash_mb4_gbs16", "cuda", "NVIDIA H100 80GB HBM3", "packed_flash", "device_adamw", 4, 16, 1.6, 1.5, 0.06)
    r_av_tpu = _make_fake_run("tpu_v6e1_av6cam_mb2_gc_gbs16", "tpu", "Cloud TPU v6e-1", "dense", "host_adamw", 2, 16, 20.0, 15.0, 4.4, grad_ckpt=True, pad_to_len=3584)
    r_av_tpu["task"] = TASK_AV_6CAM
    r_av_tpu["model"] = "nvidia/Alpamayo2-Edge"
    r_av_tpu["config"]["official_gbs"] = 64
    r_av_h100 = _make_fake_run(
        "h100_80g_av6cam_hf_flash_mb1_gbs16",
        "cuda",
        "NVIDIA H100 80GB HBM3",
        "hf_flash",
        "device_adamw",
        1,
        16,
        5.0,
        4.8,
        0.06,
        pad_to_len=None,
        parity_check={
            "dense_loss": 1.2500,
            "hf_loss": 1.2504,
            "abs_diff": 0.0004,
            "vlm_ce_diff": 0.0002,
            "expert_diff": 0.0002,
        },
    )
    r_av_h100["task"] = TASK_AV_6CAM
    r_av_h100["model"] = "nvidia/Alpamayo2-Edge"
    r_av_h100["config"]["official_gbs"] = 64

    assert classify_task(r_rob_tpu) == TASK_ROBOTICS_1CAM
    assert classify_task(r_av_tpu) == TASK_AV_6CAM

    for r in (r_rob_tpu, r_rob_h100, r_av_tpu, r_av_h100):
        (tmp_path / f"{r['run_name']}.json").write_text(json.dumps(r), encoding="utf-8")

    loaded = load_results(tmp_path)
    by_task = group_results_by_task(loaded)
    assert set(by_task.keys()) == {TASK_ROBOTICS_1CAM, TASK_AV_6CAM}

    md = render_report(loaded)
    assert "Cross-Task Comparison: 1-Camera Robotics vs 6-Camera AV" in md
    assert "Task: 1-Camera Robotics" in md
    assert "Task: 6-Camera Autonomous Driving" in md
    assert "Projected Full SFT (`GBS=64`, Amortized Optimizer)" in md
    assert "Native HF Joint Forward parity" in md
    assert "vlm_ce_diff=0.000200" in md

    plot_results(loaded, tmp_path)
    for png in (
        "loss_curves.png",
        "cost_comparison.png",
        "av6cam_loss_curves.png",
        "av6cam_cost_comparison.png",
        "robotics_vs_av_comparison.png",
    ):
        p = tmp_path / png
        assert p.is_file()
        assert p.stat().st_size > 10_000


def test_plot_io_examples(tmp_path: Path):
    plot_io_examples(tmp_path)
    for png in ("example_robotics_io.png", "example_av6cam_io.png"):
        p = tmp_path / png
        assert p.is_file()
        assert p.stat().st_size > 20_000
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

