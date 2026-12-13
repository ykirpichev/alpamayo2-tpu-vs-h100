"""Aggregate TPU v6e, strict Modal H100 80GB, and Modal H200-at-H100-price results into reports and charts.

Supports both single-task (1-camera Robotics) and multi-task (1-camera Robotics + 6-camera AV)
result directories without ever conflating hardware tiers or tasks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from a2e_bench.pricing import (
    HW_CUDA_OTHER,
    HW_MODAL_H100_STRICT,
    HW_MODAL_H200_AT_H100_PRICE,
    HW_TPU_V6E,
    OFFICIAL_FULL_SFT_GBS,
    OFFICIAL_FULL_SFT_SAMPLES,
    OFFICIAL_FULL_SFT_STEPS,
    TASK_AV_6CAM,
    TASK_ROBOTICS_1CAM,
    PriceTier,
    amortized_step_time_s,
    amortized_throughput_samples_per_s,
    classify_hardware,
    classify_task,
    cost_per_1k_samples,
    infer_tpu_chips,
    modal_h100_tiers,
    modal_h200_at_h100_price_tiers,
    projected_full_sft_cost,
    tpu_v6e_tiers,
)

GROUP_ORDER = {
    HW_TPU_V6E: 0,
    HW_MODAL_H100_STRICT: 1,
    HW_MODAL_H200_AT_H100_PRICE: 2,
    HW_CUDA_OTHER: 3,
}

GROUP_LABELS = {
    HW_TPU_V6E: "Cloud TPU v6e",
    HW_MODAL_H100_STRICT: "Modal H100 80GB (strict)",
    HW_MODAL_H200_AT_H100_PRICE: "Modal H200 (H100 price)",
    HW_CUDA_OTHER: "CUDA (other)",
}

TASK_ORDER = {
    TASK_ROBOTICS_1CAM: 0,
    TASK_AV_6CAM: 1,
}

TASK_TITLES = {
    TASK_ROBOTICS_1CAM: "1-Camera Robotics (`Alpamayo2-Edge-Robotics`)",
    TASK_AV_6CAM: "6-Camera Autonomous Driving (`av_6cam`)",
}

TASK_SHORT_LABELS = {
    TASK_ROBOTICS_1CAM: "1-Cam Robotics",
    TASK_AV_6CAM: "6-Cam AV",
}


def load_results(results_dir: Path) -> list[dict]:
    out = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "summary" in data and "steps" in data:
            out.append(data)
    out.sort(
        key=lambda r: (
            TASK_ORDER.get(classify_task(r), 99),
            GROUP_ORDER.get(classify_hardware(r), 99),
            r.get("run_name", ""),
        )
    )
    return out


def group_results_by_task(results: list[dict]) -> dict[str, list[dict]]:
    by_task: dict[str, list[dict]] = {}
    for r in results:
        t = classify_task(r)
        by_task.setdefault(t, []).append(r)
    return dict(sorted(by_task.items(), key=lambda kv: (TASK_ORDER.get(kv[0], 99), kv[0])))


def group_results(results: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {
        HW_TPU_V6E: [],
        HW_MODAL_H100_STRICT: [],
        HW_MODAL_H200_AT_H100_PRICE: [],
        HW_CUDA_OTHER: [],
    }
    for r in results:
        hw_key = classify_hardware(r)
        groups.setdefault(hw_key, []).append(r)
    return groups


def run_measured_sps(result: dict) -> float:
    return float(result["summary"]["steady_samples_per_s"])


def _steady_non_opt_s(result: dict) -> float | None:
    s = result["summary"]
    fb = s.get("steady_fwd_bwd_s")
    data = s.get("steady_data_s")
    if fb is not None and data is not None:
        return float(fb) + float(data)
    return None


def task_target_gbs(task_results: list[dict]) -> int:
    """Return the official full-SFT global batch size for a task (1024 for Robotics, 64 for AV)."""
    for r in task_results:
        gbs = r.get("config", {}).get("official_gbs")
        if gbs is not None and int(gbs) > 0:
            return int(gbs)
    if task_results and classify_task(task_results[0]) == TASK_AV_6CAM:
        return 64
    return OFFICIAL_FULL_SFT_GBS


def run_amortized_sps(result: dict, target_gbs: int | None = None) -> float:
    cfg = result["config"]
    s = result["summary"]
    if target_gbs is None:
        gbs_cfg = cfg.get("official_gbs")
        if gbs_cfg is not None and int(gbs_cfg) > 0:
            target_gbs = int(gbs_cfg)
        elif classify_task(result) == TASK_AV_6CAM:
            target_gbs = 64
        else:
            target_gbs = OFFICIAL_FULL_SFT_GBS
    return amortized_throughput_samples_per_s(
        measured_gbs=int(cfg["global_batch_size"]),
        steady_step_s=float(s["steady_median_step_s"]),
        steady_opt_s=float(s["steady_opt_s"]),
        target_gbs=target_gbs,
        steady_non_opt_s=_steady_non_opt_s(result),
    )


def best_run(runs: list[dict], metric_fn) -> dict | None:
    if not runs:
        return None
    return max(runs, key=metric_fn)


def format_cost_ratio(tpu_c1k: float, gpu_c1k: float) -> str:
    if gpu_c1k <= 0:
        return "n/a"
    r = tpu_c1k / gpu_c1k
    if r < 0.995:
        return f"{r:.2f}x ({(1.0 - r) * 100:.0f}% cheaper)"
    if r > 1.005:
        return f"{r:.2f}x ({(r - 1.0) * 100:.0f}% costlier)"
    return "1.00x (parity)"


def _format_flags(cfg: dict) -> str:
    parts = []
    if cfg.get("pad_to_len") is not None:
        parts.append(f"pad={cfg['pad_to_len']}")
    if cfg.get("grad_ckpt"):
        parts.append("gc")
    if cfg.get("compile"):
        parts.append("compile")
    return ", ".join(parts) if parts else "-"


def _format_mem(hw: dict) -> str:
    if "peak_mem_reserved_gib" in hw and hw["peak_mem_reserved_gib"] is not None:
        alloc = hw.get("peak_mem_allocated_gib")
        if alloc is not None:
            return f"{alloc:.1f} / {hw['peak_mem_reserved_gib']:.1f}"
        return f"{hw['peak_mem_reserved_gib']:.1f}"
    if "peak_mem_allocated_gib" in hw and hw["peak_mem_allocated_gib"] is not None:
        return f"{hw['peak_mem_allocated_gib']:.1f}"
    return "-"


def _per_sample_seq_and_patches(result: dict) -> tuple[str, str]:
    c = result["config"]
    seq_lens = c.get("seq_lens_seen") or []
    vis_patches = c.get("vis_patches_seen") or []
    mb = max(1, int(c.get("micro_batch_size", 1)))
    seq_str = str(max(seq_lens)) if seq_lens else str(c.get("pad_to_len") or "-")
    if vis_patches:
        patches_per_sample = max(vis_patches) // mb
        vis_str = f"{patches_per_sample:,}"
    else:
        vis_str = "-"
    return seq_str, vis_str


def _append_cost_rows(
    lines: list[str],
    tiers: list[PriceTier],
    sps: float,
    run_name: str,
) -> None:
    for t in tiers:
        c1k = cost_per_1k_samples(t.hourly_usd, sps)
        hrs, usd = projected_full_sft_cost(t.hourly_usd, sps)
        lines.append(
            f"| **{t.platform} — {t.tier}** | `{run_name}` | ${t.hourly_usd:.4f} | {sps:.2f} | "
            f"**${c1k:.4f}** | {hrs:.1f} h | **${usd:,.0f}** | {t.source} |"
        )


def _append_ratio_block(
    lines: list[str],
    heading: str,
    tpu_run: dict,
    tpu_sps: float,
    gpu_label: str,
    gpu_run: dict,
    gpu_sps: float,
    heading_level: str = "####",
) -> None:
    chips = infer_tpu_chips(tpu_run)
    t_tiers = {t.tier: t for t in tpu_v6e_tiers(chips)}
    g_tiers = modal_h100_tiers(cpu_cores=8, ram_gib=64, gpus=1)
    gpu_only_hr = g_tiers[0].hourly_usd
    gpu_ctr_hr = g_tiers[1].hourly_usd

    def _pair(t_tier_name: str, g_hr: float) -> str:
        t_c1k = cost_per_1k_samples(t_tiers[t_tier_name].hourly_usd, tpu_sps)
        g_c1k = cost_per_1k_samples(g_hr, gpu_sps)
        return format_cost_ratio(t_c1k, g_c1k)

    spot_hr = t_tiers["Spot"].hourly_usd
    cud3_hr = t_tiers["3-year CUD"].hourly_usd
    flex_hr = t_tiers["Flex-start / DWS"].hourly_usd
    cud1_hr = t_tiers["1-year CUD"].hourly_usd
    od_hr = t_tiers["On-demand"].hourly_usd

    lines += [
        "",
        f"{heading_level} {heading}",
        "",
        f"- **TPU (`{tpu_run['run_name']}`)**: `{tpu_sps:.2f}` samp/s vs **{gpu_label} (`{gpu_run['run_name']}`)**: `{gpu_sps:.2f}` samp/s "
        f"(throughput ratio TPU / GPU = **{tpu_sps / gpu_sps:.2f}x**)",
        f"- **TPU Spot (${spot_hr:.3f}/h) vs {gpu_label} (GPU-only ${gpu_only_hr:.3f}/h)**: {_pair('Spot', gpu_only_hr)}",
        f"- **TPU Spot (${spot_hr:.3f}/h) vs {gpu_label} (Container 8c/64G ${gpu_ctr_hr:.3f}/h)**: {_pair('Spot', gpu_ctr_hr)}",
        f"- **TPU 3y CUD (${cud3_hr:.3f}/h) vs {gpu_label} (GPU-only ${gpu_only_hr:.3f}/h)**: {_pair('3-year CUD', gpu_only_hr)}",
        f"- **TPU Flex-start (${flex_hr:.3f}/h) vs {gpu_label} (GPU-only ${gpu_only_hr:.3f}/h)**: {_pair('Flex-start / DWS', gpu_only_hr)}",
        f"- **TPU 1y CUD (${cud1_hr:.3f}/h) vs {gpu_label} (GPU-only ${gpu_only_hr:.3f}/h)**: {_pair('1-year CUD', gpu_only_hr)}",
        f"- **TPU On-demand (${od_hr:.3f}/h) vs {gpu_label} (GPU-only ${gpu_only_hr:.3f}/h)**: {_pair('On-demand', gpu_only_hr)}",
    ]


def _find_empirical_amortization_checks(results: list[dict]) -> list[str]:
    """Compare measured GBS>16 runs against predictions made from matching GBS=16 runs."""
    by_sig: dict[tuple, list[dict]] = {}
    for r in results:
        c = r["config"]
        sig = (
            classify_task(r),
            classify_hardware(r),
            c.get("mode"),
            c.get("optimizer"),
            bool(c.get("grad_ckpt")),
            bool(c.get("compile", False)),
            int(c.get("micro_batch_size", 0)),
            c.get("pad_to_len"),
        )
        by_sig.setdefault(sig, []).append(r)

    checks = []
    for runs in by_sig.values():
        if len(runs) < 2:
            continue
        runs_sorted = sorted(runs, key=lambda r: int(r["config"]["global_batch_size"]))
        base = runs_sorted[0]
        base_gbs = int(base["config"]["global_batch_size"])
        for bigger in runs_sorted[1:]:
            big_gbs = int(bigger["config"]["global_batch_size"])
            if big_gbs <= base_gbs:
                continue
            pred_sps = run_amortized_sps(base, target_gbs=big_gbs)
            meas_sps = run_measured_sps(bigger)
            err_pct = (pred_sps - meas_sps) / meas_sps * 100.0 if meas_sps > 0 else float("nan")
            checks.append(
                f"- `{base['run_name']}` (GBS={base_gbs}, measured `{run_measured_sps(base):.2f}` samp/s) "
                f"projects `{pred_sps:.2f}` samp/s at GBS={big_gbs} vs actual `{bigger['run_name']}` "
                f"measured `{meas_sps:.2f}` samp/s (model delta `{err_pct:+.1f}%`)."
            )
    return checks


def _render_task_sections(lines: list[str], results: list[dict], prefix_h: str = "##") -> None:
    """Render Measured Runs, Amortized Projection, Raw Cost, and Projected Cost sections for one task."""
    sub_h = prefix_h + "#"
    sub2_h = sub_h + "#"
    target_gbs = task_target_gbs(results)
    task_key = classify_task(results[0]) if results else TASK_ROBOTICS_1CAM
    sample_r = results[0] if results else {}
    sample_cfg = sample_r.get("config", {})
    model_repo = sample_r.get("model", "nvidia/Alpamayo2-Edge-Robotics")
    model_rev = sample_r.get("model_revision", "")
    trainable_p = sample_cfg.get("trainable_params")
    total_p = sample_cfg.get("total_params")
    frozen_t = sample_cfg.get("frozen_tensors", 0)

    if task_key == TASK_AV_6CAM:
        cams = sample_cfg.get("num_cameras", 6)
        frames = sample_cfg.get("frames_per_sample", 22)
        vis_tok = sample_cfg.get("visual_tokens_per_sample", 2892)
        vis_pat = sample_cfg.get("visual_patches_per_sample", 11568)
        p_str = f"{trainable_p:,} trainable / {total_p:,} total params" if trainable_p and total_p else "2.65B params"
        lines += [
            "",
            f"Model: `{model_repo}` (`{model_rev}`, {p_str}, {frozen_t} frozen tensors). "
            f"Input: **{cams} surround cameras, {frames} RGB frames/sample** ({vis_tok:,} visual tokens / {vis_pat:,} patches), "
            f"joint VLM CE + detached-KV trajectory expert flow-matching loss, official `GBS={target_gbs}` (`configs/sft_base.yaml`).",
        ]

    groups = group_results(results)
    tpu_runs = groups[HW_TPU_V6E]
    h100_runs = groups[HW_MODAL_H100_STRICT]
    h200_runs = groups[HW_MODAL_H200_AT_H100_PRICE]

    # 1. Raw Measured Runs
    lines += [
        "",
        f"{prefix_h} 1. Measured Runs (Raw Steady-State Throughput)",
        "",
        "All timings below are raw measured steady-state medians after warmup (`bench_warmup_steps`). "
        "Memory is reported as `allocated / reserved GiB` on CUDA (`-` where TorchTPU does not expose peak HBM).",
        "",
        "| Run | Platform Group | Hardware | Mode | Flags | Opt | MB / GBS | 1st Step (s) | Steady Step (s) | Fwd+Bwd (s) | Opt (s) | Opt % | Measured samp/s | Loss (start → end) | Peak Mem (GiB) |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for r in results:
        c = r["config"]
        s = r["summary"]
        hw = r["hardware"]
        hw_key = classify_hardware(r)
        opt_pct = (s["steady_opt_s"] / s["steady_median_step_s"] * 100.0) if s["steady_median_step_s"] > 0 else 0.0
        lines.append(
            f"| `{r['run_name']}` | {GROUP_LABELS.get(hw_key, hw_key)} | {hw.get('device_name', hw['backend'])} | "
            f"`{c['mode']}` | {_format_flags(c)} | `{c['optimizer']}` | "
            f"{c['micro_batch_size']} / {c['global_batch_size']} | "
            f"{s['first_step_s']:.2f} | {s['steady_median_step_s']:.2f} | {s['steady_fwd_bwd_s']:.2f} | "
            f"{s['steady_opt_s']:.2f} | {opt_pct:.1f}% | **{s['steady_samples_per_s']:.2f}** | "
            f"{s['initial_loss']:.4f} → {s['final_loss']:.4f} | {_format_mem(hw)} |"
        )

    # 2. Measured vs Projected Full-SFT Throughput
    recipe_note = (
        f"The official NVIDIA SFT recipe (`NVlabs/alpamayo-recipes`) uses **`GBS={OFFICIAL_FULL_SFT_GBS}` × `{OFFICIAL_FULL_SFT_STEPS:,}` updates = `{OFFICIAL_FULL_SFT_SAMPLES:,}` sample-passes** (256 micro-batches per update at `MB=4`, or 512 micro-batches at `MB=2`)."
        if target_gbs == OFFICIAL_FULL_SFT_GBS
        else f"The official NVIDIA 6-camera AV SFT recipe (`configs/sft_base.yaml`) uses **`GBS={target_gbs}`** ({target_gbs} micro-batches per update at `MB=1`, or {target_gbs // 2} micro-batches at `MB=2`). For cross-task cost comparability, projected full-run totals also scale to the `{OFFICIAL_FULL_SFT_SAMPLES:,}`-sample reference budget alongside exact `$/1k samples`."
    )
    lines += [
        "",
        f"{prefix_h} 2. Raw Measured vs Projected Full-SFT (`GBS={target_gbs}`) Throughput",
        "",
        f"{recipe_note} "
        "At small benchmark batch sizes (`GBS=16`), host-side `HostMasterAdamW` runs more frequently than in full SFT. "
        "We report **both** raw measured throughput and the amortized-optimizer projection side by side and never conflate them:",
        "",
        "```text",
        "non_opt_s = max(steady_step_s - steady_opt_s, steady_fwd_bwd_s + steady_data_s)",
        f"projected_step_s(GBS={target_gbs}) = ({target_gbs} / measured_GBS) * non_opt_s + steady_opt_s",
        f"projected_samp_per_s(GBS={target_gbs}) = {target_gbs} / projected_step_s(GBS={target_gbs})",
        "```",
        "",
        f"| Run | Platform Group | MB / GBS | Micro-batches @ GBS={target_gbs} | Measured Opt % | Raw Measured samp/s | Projected Opt % @ GBS={target_gbs} | Projected samp/s @ GBS={target_gbs} | Uplift |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        c = r["config"]
        s = r["summary"]
        hw_key = classify_hardware(r)
        mb = int(c["micro_batch_size"])
        gbs = int(c["global_batch_size"])
        mb_at_target = target_gbs // mb if mb > 0 else 0
        meas_opt_pct = (s["steady_opt_s"] / s["steady_median_step_s"] * 100.0) if s["steady_median_step_s"] > 0 else 0.0
        proj_step_s = amortized_step_time_s(
            gbs,
            s["steady_median_step_s"],
            s["steady_opt_s"],
            target_gbs,
            steady_non_opt_s=_steady_non_opt_s(r),
        )
        proj_opt_pct = (s["steady_opt_s"] / proj_step_s * 100.0) if proj_step_s > 0 else 0.0
        meas_sps = run_measured_sps(r)
        proj_sps = run_amortized_sps(r, target_gbs)
        uplift = (proj_sps / meas_sps - 1.0) * 100.0 if meas_sps > 0 else 0.0
        if abs(uplift) < 0.05:
            uplift = 0.0
        lines.append(
            f"| `{r['run_name']}` | {GROUP_LABELS.get(hw_key, hw_key)} | {mb} / {gbs} | {mb_at_target} | "
            f"{meas_opt_pct:.1f}% | {meas_sps:.2f} | {proj_opt_pct:.2f}% | **{proj_sps:.2f}** | {uplift:+.1f}% |"
        )

    emp_checks = _find_empirical_amortization_checks(results)
    if emp_checks:
        lines += ["", f"{sub_h} Empirical Amortization Sanity Check", ""] + emp_checks

    # 3. Cost Comparison — Raw Measured Steady-State Throughput
    best_tpu_meas = best_run(tpu_runs, run_measured_sps)
    best_h100_meas = best_run(h100_runs, run_measured_sps)
    best_h100_dense_meas = best_run([r for r in h100_runs if r["config"]["mode"] == "dense"], run_measured_sps)
    best_h200_meas = best_run(h200_runs, run_measured_sps)

    lines += [
        "",
        f"{prefix_h} 3. Cost Comparison — Raw Measured Steady-State Throughput",
        "",
        f"Uses each platform's fastest **raw measured** steady-state `samp/s` (no optimizer amortization beyond the run's measured GBS). "
        f"Full-run reference budget = **{OFFICIAL_FULL_SFT_SAMPLES:,} sample-passes**.",
        "",
        "| Platform & Pricing Tier | Best Measured Run | $/hr | Raw Measured samp/s | $/1k samples | Full SFT (hrs, 1 unit) | Full SFT ($) | Source |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    if best_tpu_meas:
        chips = infer_tpu_chips(best_tpu_meas)
        _append_cost_rows(lines, tpu_v6e_tiers(chips), run_measured_sps(best_tpu_meas), best_tpu_meas["run_name"])
    if best_h100_meas:
        _append_cost_rows(
            lines, modal_h100_tiers(cpu_cores=8, ram_gib=64, gpus=1), run_measured_sps(best_h100_meas), best_h100_meas["run_name"]
        )
    if best_h200_meas:
        _append_cost_rows(
            lines,
            modal_h200_at_h100_price_tiers(cpu_cores=8, ram_gib=64, gpus=1),
            run_measured_sps(best_h200_meas),
            best_h200_meas["run_name"],
        )

    if best_tpu_meas and (best_h100_meas or best_h200_meas):
        lines += ["", f"{sub_h} Headline Cost Ratios — Raw Measured (`< 1.0x` means TPU is cheaper)"]
        if best_h100_meas:
            _append_ratio_block(
                lines,
                "TPU v6e vs Strict Modal H100 80GB (Best vs Best, Raw Measured)",
                best_tpu_meas,
                run_measured_sps(best_tpu_meas),
                "Strict Modal H100 80GB",
                best_h100_meas,
                run_measured_sps(best_h100_meas),
                heading_level=sub2_h,
            )
        if best_h100_dense_meas and (not best_h100_meas or best_h100_dense_meas["run_name"] != best_h100_meas["run_name"]):
            _append_ratio_block(
                lines,
                "TPU v6e vs Strict Modal H100 80GB (Dense SDPA vs Dense SDPA Parity, Raw Measured)",
                best_tpu_meas,
                run_measured_sps(best_tpu_meas),
                "Strict Modal H100 80GB (Dense SDPA)",
                best_h100_dense_meas,
                run_measured_sps(best_h100_dense_meas),
                heading_level=sub2_h,
            )
        if best_h200_meas:
            _append_ratio_block(
                lines,
                'TPU v6e vs Modal H200 Served at H100 Price (`gpu="H100"`, Raw Measured)',
                best_tpu_meas,
                run_measured_sps(best_tpu_meas),
                "Modal H200 (H100 price)",
                best_h200_meas,
                run_measured_sps(best_h200_meas),
                heading_level=sub2_h,
            )

    # 4. Cost Comparison — Projected Full SFT (Amortized Optimizer)
    proj_metric = lambda r: run_amortized_sps(r, target_gbs)
    best_tpu_proj = best_run(tpu_runs, proj_metric)
    best_h100_proj = best_run(h100_runs, proj_metric)
    best_h100_dense_proj = best_run([r for r in h100_runs if r["config"]["mode"] == "dense"], proj_metric)
    best_h200_proj = best_run(h200_runs, proj_metric)

    lines += [
        "",
        f"{prefix_h} 4. Cost Comparison — Projected Full SFT (`GBS={target_gbs}`, Amortized Optimizer)",
        "",
        f"Uses each platform's fastest **projected `GBS={target_gbs}`** throughput where per-step optimizer time "
        f"(`HostMasterAdamW` on TPU, `DeviceAdamW` on GPU) is amortized across `{target_gbs} / MB` micro-batches.",
        "",
        f"| Platform & Pricing Tier | Source Run | $/hr | Projected samp/s (GBS={target_gbs}) | $/1k samples | Full SFT (hrs, 1 unit) | Full SFT ($) | Source |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    if best_tpu_proj:
        chips = infer_tpu_chips(best_tpu_proj)
        _append_cost_rows(lines, tpu_v6e_tiers(chips), run_amortized_sps(best_tpu_proj, target_gbs), best_tpu_proj["run_name"])
    if best_h100_proj:
        _append_cost_rows(
            lines,
            modal_h100_tiers(cpu_cores=8, ram_gib=64, gpus=1),
            run_amortized_sps(best_h100_proj, target_gbs),
            best_h100_proj["run_name"],
        )
    if best_h200_proj:
        _append_cost_rows(
            lines,
            modal_h200_at_h100_price_tiers(cpu_cores=8, ram_gib=64, gpus=1),
            run_amortized_sps(best_h200_proj, target_gbs),
            best_h200_proj["run_name"],
        )

    if best_tpu_proj and (best_h100_proj or best_h200_proj):
        lines += ["", f"{sub_h} Headline Cost Ratios — Projected Full SFT (`GBS={target_gbs}`, `< 1.0x` means TPU is cheaper)"]
        if best_h100_proj:
            _append_ratio_block(
                lines,
                f"TPU v6e vs Strict Modal H100 80GB (Best vs Best, Projected GBS={target_gbs})",
                best_tpu_proj,
                run_amortized_sps(best_tpu_proj, target_gbs),
                "Strict Modal H100 80GB",
                best_h100_proj,
                run_amortized_sps(best_h100_proj, target_gbs),
                heading_level=sub2_h,
            )
        if best_h100_dense_proj and (not best_h100_proj or best_h100_dense_proj["run_name"] != best_h100_proj["run_name"]):
            _append_ratio_block(
                lines,
                f"TPU v6e vs Strict Modal H100 80GB (Dense SDPA vs Dense SDPA Parity, Projected GBS={target_gbs})",
                best_tpu_proj,
                run_amortized_sps(best_tpu_proj, target_gbs),
                "Strict Modal H100 80GB (Dense SDPA)",
                best_h100_dense_proj,
                run_amortized_sps(best_h100_dense_proj, target_gbs),
                heading_level=sub2_h,
            )
        if best_h200_proj:
            _append_ratio_block(
                lines,
                f'TPU v6e vs Modal H200 Served at H100 Price (`gpu="H100"`, Projected GBS={target_gbs})',
                best_tpu_proj,
                run_amortized_sps(best_tpu_proj, target_gbs),
                "Modal H200 (H100 price)",
                best_h200_proj,
                run_amortized_sps(best_h200_proj, target_gbs),
                heading_level=sub2_h,
            )


def _render_cross_task_summary(lines: list[str], by_task: dict[str, list[dict]]) -> None:
    lines += [
        "",
        "## Cross-Task Comparison: 1-Camera Robotics vs 6-Camera AV",
        "",
        "Side-by-side scaling summary showing how 6 surround cameras affect sequence length, visual patches/sample, throughput, and cost per 1,000 samples (projected at each task's official recipe GBS: `1024` for Robotics, `64` for 6-cam AV):",
        "",
        "| Task | Platform | Best Run (Raw / Proj) | Seq Len | Vis Patches/sample | Raw samp/s | Projected Official-GBS samp/s | Raw $/1k | Projected $/1k |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for task_key, t_results in by_task.items():
        t_label = TASK_SHORT_LABELS.get(task_key, task_key)
        groups = group_results(t_results)
        for hw_key, tier_label, hourly_fn in (
            (HW_TPU_V6E, "TPU v6e Spot ($0.671/chip-h)", lambda r: tpu_v6e_tiers(infer_tpu_chips(r))[0].hourly_usd),
            (HW_TPU_V6E, "TPU v6e On-demand ($2.70/chip-h)", lambda r: tpu_v6e_tiers(infer_tpu_chips(r))[-1].hourly_usd),
            (HW_MODAL_H100_STRICT, "Strict H100 80GB GPU-only ($3.95/h)", lambda r: modal_h100_tiers(8, 64, 1)[0].hourly_usd),
            (HW_MODAL_H100_STRICT, "Strict H100 80GB Ctr 8c/64G ($4.84/h)", lambda r: modal_h100_tiers(8, 64, 1)[1].hourly_usd),
        ):
            runs = groups.get(hw_key, [])
            if not runs:
                continue
            b_raw = best_run(runs, run_measured_sps)
            b_proj = best_run(runs, run_amortized_sps)
            assert b_raw is not None and b_proj is not None
            raw_sps = run_measured_sps(b_raw)
            proj_sps = run_amortized_sps(b_proj)
            hr_raw = hourly_fn(b_raw)
            hr_proj = hourly_fn(b_proj)
            seq_s, vis_s = _per_sample_seq_and_patches(b_raw)
            run_col = f"`{b_raw['run_name']}`" if b_raw["run_name"] == b_proj["run_name"] else f"`{b_raw['run_name']}` / `{b_proj['run_name']}`"
            lines.append(
                f"| **{t_label}** | {tier_label} | {run_col} | {seq_s} | {vis_s} | "
                f"{raw_sps:.2f} | **{proj_sps:.2f}** | "
                f"${cost_per_1k_samples(hr_raw, raw_sps):.4f} | **${cost_per_1k_samples(hr_proj, proj_sps):.4f}** |"
            )


def render_report(results: list[dict]) -> str:
    by_task = group_results_by_task(results)
    multi_task = len(by_task) > 1

    groups_all = group_results(results)
    tpu_all = groups_all[HW_TPU_V6E]
    h100_all = groups_all[HW_MODAL_H100_STRICT]
    h200_all = groups_all[HW_MODAL_H200_AT_H100_PRICE]

    sample_cfg = results[0]["config"] if results else {}
    trainable_p = sample_cfg.get("trainable_params")
    total_p = sample_cfg.get("total_params")
    frozen_t = sample_cfg.get("frozen_tensors", 16)
    param_note = (
        f"{trainable_p:,} trainable / {total_p:,} total params, {frozen_t} unreached tensors frozen"
        if trainable_p and total_p
        else f"2.6B VLA, {frozen_t} unreached tensors frozen"
    )

    title = (
        "# Alpamayo 2 Edge (2.6B VLA): Cloud TPU v6e vs Modal H100 Finetuning & Cost Report (1-Cam Robotics & 6-Cam AV)"
        if multi_task
        else "# Alpamayo 2 Edge for Robotics (2.6B VLA): Cloud TPU v6e vs Modal H100 Finetuning & Cost Report"
    )

    if multi_task:
        model_parts = []
        for tk, t_runs in by_task.items():
            sr = t_runs[0]
            sc = sr.get("config", {})
            tp, totp = sc.get("trainable_params"), sc.get("total_params")
            ft = sc.get("frozen_tensors", 0)
            p_desc = f"{tp:,} trainable / {totp:,} total, {ft} frozen" if tp and totp else f"{ft} frozen"
            model_parts.append(f"`{sr.get('model', '')}` (`{sr.get('model_revision', '')[:12]}`, {p_desc})")
        model_line = "Models: " + " | ".join(model_parts) + " — BF16 compute + FP32 master weights."
    else:
        model_line = (
            f"Model: `{results[0].get('model', 'nvidia/Alpamayo2-Edge-Robotics')}` "
            f"(`{results[0].get('model_revision', '633166207f038c0f2f986b98bb2237e081f07c0d')}`, "
            f"{param_note}, BF16 compute + FP32 master weights)."
            if results
            else "Model: `nvidia/Alpamayo2-Edge-Robotics` (BF16 compute + FP32 master weights)."
        )

    lines = [
        title,
        "",
        model_line,
        "",
        "## Hardware Transparency & Numerical Parity",
        "",
    ]

    if h200_all:
        lines.append(
            '- **Modal `gpu="H100"` vs strict `gpu="H100!"`**: Modal\'s default `gpu="H100"` transparently '
            "served **`NVIDIA H200`** (141 GB HBM3e) while billing at Modal's H100 rate (`$3.9492/hr` GPU-only, "
            "`$4.8380/hr` for 8 vCPU / 64 GiB RAM container). Strict `NVIDIA H100 80GB HBM3` runs use "
            '`gpu="H100!"` and are reported in a completely separate bucket below so H200 and H100 80GB '
            "are never conflated."
        )
    if h100_all:
        lines.append(f"- **Strict Modal H100 80GB runs**: {len(h100_all)} run(s) verified on `NVIDIA H100 80GB HBM3`.")
    if tpu_all:
        tpu_devs = sorted({r["hardware"].get("device_name", "Cloud TPU v6e-1") for r in tpu_all})
        lines.append(f"- **GCP Cloud TPU v6e runs**: {len(tpu_all)} run(s) verified on `{', '.join(tpu_devs)}`.")

    seen_parity: set[tuple[str, str, float, float, float]] = set()
    for r in results:
        pc = r.get("parity_check")
        if pc:
            t_key = classify_task(r)
            dev = r["hardware"].get("device_name", r["hardware"]["backend"])
            ref_key = "packed_loss" if "packed_loss" in pc else "hf_loss"
            ref_label = "Packed FlashAttention-2" if ref_key == "packed_loss" else "Native HF Joint Forward"
            ref_val = float(pc.get(ref_key, 0.0))
            dense_val = float(pc.get("dense_loss", 0.0))
            diff_val = float(pc.get("abs_diff", abs(dense_val - ref_val)))
            key = (t_key, dev, round(dense_val, 6), round(ref_val, 6), round(diff_val, 6))
            if key not in seen_parity:
                seen_parity.add(key)
                task_prefix = f"[{TASK_SHORT_LABELS.get(t_key, t_key)}] " if multi_task else ""
                extra = ""
                if "vlm_ce_diff" in pc and "expert_diff" in pc:
                    extra = f" (`vlm_ce_diff={pc['vlm_ce_diff']:.6f}`, `expert_diff={pc['expert_diff']:.6f}`)"
                lines.append(
                    f"- **Dense SDPA vs {ref_label} parity {task_prefix}({dev})**: "
                    f"`dense_loss={dense_val:.6f}`, `{ref_key}={ref_val:.6f}`, "
                    f"`abs_diff={diff_val:.6f}`{extra}."
                )

    if multi_task:
        _render_cross_task_summary(lines, by_task)
        for task_key, t_results in by_task.items():
            lines += ["", f"## Task: {TASK_TITLES.get(task_key, task_key)}"]
            _render_task_sections(lines, t_results, prefix_h="###")
    else:
        _render_task_sections(lines, results, prefix_h="##")

    lines.append("")
    return "\n".join(lines)


def _plot_task_figures(
    results: list[dict],
    out_dir: Path,
    loss_filename: str,
    cost_filename: str,
    title_prefix: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    groups = group_results(results)

    palettes = {
        HW_TPU_V6E: ["#0b57d0", "#1a73e8", "#4285f4", "#00acc1", "#3949ab", "#0277bd"],
        HW_MODAL_H100_STRICT: ["#1b5e20", "#43a047", "#76b900", "#558b2f"],
        HW_MODAL_H200_AT_H100_PRICE: ["#e65100", "#fb8c00", "#ffb300", "#d84315"],
        HW_CUDA_OTHER: ["#6a1b9a", "#8e24aa"],
    }
    linestyles = {
        HW_TPU_V6E: "-",
        HW_MODAL_H100_STRICT: "--",
        HW_MODAL_H200_AT_H100_PRICE: ":",
        HW_CUDA_OTHER: "-.",
    }
    markers = {
        HW_TPU_V6E: "o",
        HW_MODAL_H100_STRICT: "s",
        HW_MODAL_H200_AT_H100_PRICE: "^",
        HW_CUDA_OTHER: "D",
    }

    # 1. Loss curves (2-panel: vs Optimizer Step, and vs Cumulative Samples Seen)
    tag_preview = [f"{r['run_name']} [{GROUP_LABELS.get(classify_hardware(r), classify_hardware(r))}]" for r in results]
    max_tag_len = max((len(t) for t in tag_preview), default=0)
    ncol = 2 if (len(results) <= 6 or max_tag_len > 58) else 3
    n_legend_rows = max(1, (len(results) + ncol - 1) // ncol)
    fig_h = 4.6 + 0.34 * n_legend_rows
    fig, (ax_step, ax_samp) = plt.subplots(1, 2, figsize=(13.4, fig_h), sharey=True)
    group_idx: dict[str, int] = {}
    for r in results:
        hw_key = classify_hardware(r)
        idx = group_idx.get(hw_key, 0)
        group_idx[hw_key] = idx + 1
        pal = palettes.get(hw_key, ["#555555"])
        color = pal[idx % len(pal)]
        ls = linestyles.get(hw_key, "-")
        mk = markers.get(hw_key, "o")

        gbs = int(r["config"]["global_batch_size"])
        xs_step = [s["step"] for s in r["steps"]]
        xs_samp = [(s["step"] + 1) * gbs for s in r["steps"]]
        ys = [s["loss"] for s in r["steps"]]
        tag = f"{r['run_name']} [{GROUP_LABELS.get(hw_key, hw_key)}]"

        ax_step.plot(xs_step, ys, color=color, linestyle=ls, marker=mk, markersize=4.0, linewidth=1.7, label=tag)
        ax_samp.plot(xs_samp, ys, color=color, linestyle=ls, marker=mk, markersize=4.0, linewidth=1.7, label=tag)

    ax_step.set(title="Loss vs Optimizer Step", xlabel="Optimizer Step", ylabel="Training Loss (FP32)")
    ax_samp.set(title="Loss vs Cumulative Samples Seen", xlabel="Cumulative Samples Processed")
    for ax in (ax_step, ax_samp):
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = ax_step.get_legend_handles_labels()
    bottom_margin = min(0.35, 0.06 + 0.055 * n_legend_rows)
    fig.suptitle(f"{title_prefix} SFT Convergence: TPU v6e vs Modal H100 / H200", fontsize=12, fontweight="bold", y=0.98)
    fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=8, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=(0.0, bottom_margin, 1.0, 0.94))
    fig.savefig(out_dir / loss_filename, dpi=160)
    plt.close(fig)

    # 2. Cost per 1,000 samples comparison: Raw Measured vs Projected Official GBS
    target_gbs = task_target_gbs(results)
    proj_fn = lambda r: run_amortized_sps(r, target_gbs)
    best_tpu_meas = best_run(groups[HW_TPU_V6E], run_measured_sps)
    best_tpu_proj = best_run(groups[HW_TPU_V6E], proj_fn)
    best_h100_meas = best_run(groups[HW_MODAL_H100_STRICT], run_measured_sps)
    best_h100_proj = best_run(groups[HW_MODAL_H100_STRICT], proj_fn)
    best_h200_meas = best_run(groups[HW_MODAL_H200_AT_H100_PRICE], run_measured_sps)
    best_h200_proj = best_run(groups[HW_MODAL_H200_AT_H100_PRICE], proj_fn)

    entries: list[tuple[str, float, float, str, str]] = []
    subtitle_parts: list[str] = []
    dividers: list[float] = []

    if best_tpu_meas and best_tpu_proj:
        chips = infer_tpu_chips(best_tpu_meas)
        t_meas_sps = run_measured_sps(best_tpu_meas)
        t_proj_sps = run_amortized_sps(best_tpu_proj, target_gbs)
        subtitle_parts.append(f"TPU v6e-{chips}: {t_meas_sps:.2f} raw / {t_proj_sps:.2f} proj samp/s")
        for t in tpu_v6e_tiers(chips):
            short_tier = t.tier.replace(" / DWS", "").replace("-year", "y")
            hr_lbl = f"${t.hourly_usd:.3f}/h" if t.hourly_usd < 1.0 else f"${t.hourly_usd:.2f}/h"
            entries.append(
                (
                    f"TPU v6e-{chips}\n{short_tier}\n({hr_lbl})",
                    cost_per_1k_samples(t.hourly_usd, t_meas_sps),
                    cost_per_1k_samples(t.hourly_usd, t_proj_sps),
                    "#1a73e8",
                    "#90caf9",
                )
            )

    if best_h100_meas and best_h100_proj:
        if entries:
            dividers.append(len(entries) - 0.5)
        g_meas_sps = run_measured_sps(best_h100_meas)
        g_proj_sps = run_amortized_sps(best_h100_proj, target_gbs)
        subtitle_parts.append(f"Strict H100 80GB: {g_meas_sps:.2f} raw / {g_proj_sps:.2f} proj samp/s")
        for t in modal_h100_tiers(cpu_cores=8, ram_gib=64, gpus=1):
            short_tier = "GPU-only" if "GPU" in t.tier else "Ctr 8c/64G"
            entries.append(
                (
                    f"Strict H100\n{short_tier}\n(${t.hourly_usd:.2f}/h)",
                    cost_per_1k_samples(t.hourly_usd, g_meas_sps),
                    cost_per_1k_samples(t.hourly_usd, g_proj_sps),
                    "#2e7d32",
                    "#a5d6a7",
                )
            )

    if best_h200_meas and best_h200_proj:
        if entries:
            dividers.append(len(entries) - 0.5)
        h2_meas_sps = run_measured_sps(best_h200_meas)
        h2_proj_sps = run_amortized_sps(best_h200_proj, target_gbs)
        subtitle_parts.append(f"Modal H200*: {h2_meas_sps:.2f} raw / {h2_proj_sps:.2f} proj samp/s")
        for t in modal_h200_at_h100_price_tiers(cpu_cores=8, ram_gib=64, gpus=1):
            short_tier = "GPU-only" if "GPU" in t.tier else "Ctr 8c/64G"
            entries.append(
                (
                    f"Modal H200*\n{short_tier}\n(${t.hourly_usd:.2f}/h)",
                    cost_per_1k_samples(t.hourly_usd, h2_meas_sps),
                    cost_per_1k_samples(t.hourly_usd, h2_proj_sps),
                    "#e65100",
                    "#ffcc80",
                )
            )

    if entries:
        fig_w = max(10.0, 1.42 * len(entries))
        fig, ax = plt.subplots(figsize=(fig_w, 5.5))
        x = np.arange(len(entries))
        width = 0.38

        labels = [e[0] for e in entries]
        raw_vals = [e[1] for e in entries]
        proj_vals = [e[2] for e in entries]
        raw_colors = [e[3] for e in entries]
        proj_colors = [e[4] for e in entries]

        rects_raw = ax.bar(x - width / 2, raw_vals, width, color=raw_colors, edgecolor="#222222", linewidth=0.5)
        rects_proj = ax.bar(
            x + width / 2,
            proj_vals,
            width,
            color=proj_colors,
            edgecolor="#222222",
            linewidth=0.5,
            hatch="//",
        )

        ymax = max(max(raw_vals), max(proj_vals)) * 1.18
        ax.set_ylim(0, ymax)
        val_fs = 7.4 if len(entries) >= 8 else 8.0

        for rect, val in zip(rects_raw, raw_vals):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                val + ymax * 0.012,
                f"${val:.3f}",
                ha="center",
                va="bottom",
                fontsize=val_fs,
                fontweight="bold",
            )
        for rect, val in zip(rects_proj, proj_vals):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                val + ymax * 0.012,
                f"${val:.3f}",
                ha="center",
                va="bottom",
                fontsize=val_fs - 0.2,
                color="#333333",
            )

        for div in dividers:
            ax.axvline(div, color="#bbbbbb", linestyle="--", linewidth=1.0)

        from matplotlib.patches import Patch

        legend_handles = [
            Patch(facecolor="#555555", edgecolor="#222222", label="Raw Measured Steady-State"),
            Patch(
                facecolor="#cccccc",
                edgecolor="#222222",
                hatch="//",
                label=f"Projected Full SFT (GBS={target_gbs}, Amortized Opt)",
            ),
        ]
        ax.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=2,
            fontsize=8.5,
            frameon=True,
        )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.2)
        ax.set_ylabel("USD per 1,000 sample-passes ($ / 1k samples)", fontsize=9.5)
        fig.suptitle(
            f"{title_prefix} Finetuning Cost ($ / 1,000 samples)\n" + "  |  ".join(subtitle_parts),
            fontsize=10.5,
            fontweight="bold",
            y=0.98,
        )
        ax.grid(True, axis="y", alpha=0.3, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if best_h200_meas:
            fig.text(
                0.5,
                0.01,
                '*Modal gpu="H100" transparently served NVIDIA H200 billed at H100 pricing ($3.9492/h GPU-only); Strict H100 uses gpu="H100!".',
                ha="center",
                fontsize=7.8,
                color="#555555",
            )
            fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.91))
        else:
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))

        fig.savefig(out_dir / cost_filename, dpi=160)
        plt.close(fig)


def _plot_cross_task_comparison(by_task: dict[str, list[dict]], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    task_keys = list(by_task.keys())
    if len(task_keys) < 2:
        return

    fig, (ax_sps, ax_lat) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.0, 1.25]})
    x = np.arange(len(task_keys))
    task_labels = [TASK_SHORT_LABELS.get(k, k) for k in task_keys]

    tpu_raw_sps = []
    tpu_proj_sps = []
    h100_dense_sps = []
    h100_best_sps = []

    for tk in task_keys:
        g = group_results(by_task[tk])
        target_gbs = task_target_gbs(by_task[tk])
        b_tpu_raw = best_run(g[HW_TPU_V6E], run_measured_sps)
        b_tpu_proj = best_run(g[HW_TPU_V6E], lambda r: run_amortized_sps(r, target_gbs))
        b_h100_dense = best_run([r for r in g[HW_MODAL_H100_STRICT] if r["config"]["mode"] == "dense"], run_measured_sps)
        b_h100_best = best_run(g[HW_MODAL_H100_STRICT], run_measured_sps)

        tpu_raw_sps.append(run_measured_sps(b_tpu_raw) if b_tpu_raw else 0.0)
        tpu_proj_sps.append(run_amortized_sps(b_tpu_proj, target_gbs) if b_tpu_proj else 0.0)
        h100_dense_sps.append(run_measured_sps(b_h100_dense) if b_h100_dense else 0.0)
        h100_best_sps.append(run_measured_sps(b_h100_best) if b_h100_best else 0.0)

    w4 = 0.19
    r1 = ax_sps.bar(x - 1.5 * w4, tpu_raw_sps, w4, color="#1a73e8", edgecolor="#222222", linewidth=0.5, label="TPU v6e-1 (Raw Best)")
    r2 = ax_sps.bar(x - 0.5 * w4, tpu_proj_sps, w4, color="#90caf9", edgecolor="#222222", linewidth=0.5, hatch="//", label="TPU v6e-1 (Official GBS)")
    r3 = ax_sps.bar(x + 0.5 * w4, h100_dense_sps, w4, color="#66bb6a", edgecolor="#222222", linewidth=0.5, label="Strict H100 (Dense SDPA)")
    r4 = ax_sps.bar(x + 1.5 * w4, h100_best_sps, w4, color="#1b5e20", edgecolor="#222222", linewidth=0.5, label="Strict H100 (FlashAttn-2)")

    sps_max = max(max(tpu_raw_sps, default=0.0), max(tpu_proj_sps, default=0.0), max(h100_dense_sps, default=0.0), max(h100_best_sps, default=0.0))
    if sps_max > 0:
        ax_sps.set_ylim(0, sps_max * 1.20)
    for rects in (r1, r2, r3, r4):
        for rect in rects:
            v = rect.get_height()
            if v > 0:
                ax_sps.text(rect.get_x() + rect.get_width() / 2, v + sps_max * 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax_sps.set_xticks(x)
    ax_sps.set_xticklabels(task_labels, fontsize=9.5, fontweight="bold")
    ax_sps.set_ylabel("Throughput (samples / s)", fontsize=9.5)
    ax_sps.set_title("Throughput Scaling: 1-Cam Robotics vs 6-Cam AV", fontsize=10.5, fontweight="bold")
    ax_sps.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax_sps.grid(True, axis="y", alpha=0.3, linestyle="--")
    ax_sps.spines["top"].set_visible(False)
    ax_sps.spines["right"].set_visible(False)

    # Right panel: Per-sample latency breakdown (ms/sample: Fwd+Bwd vs Optimizer vs Data/Other)
    lat_rows: list[tuple[str, float, float, float, float]] = []
    for tk in task_keys:
        t_lbl = TASK_SHORT_LABELS.get(tk, tk)
        g = group_results(by_task[tk])
        # Pick representative TPU runs: slowest eager, fastest compiled, and fastest overall (GBS=64)
        tpu_sorted = sorted(g[HW_TPU_V6E], key=lambda r: float(r["summary"]["steady_ms_per_sample"]), reverse=True)
        tpu_picks: list[dict] = []
        seen_names: set[str] = set()
        for cand in [
            tpu_sorted[0] if tpu_sorted else None,
            next((r for r in tpu_sorted if r["config"].get("compile") and int(r["config"]["global_batch_size"]) <= 16), None),
            tpu_sorted[-1] if tpu_sorted else None,
        ]:
            if cand is not None and cand["run_name"] not in seen_names:
                seen_names.add(cand["run_name"])
                tpu_picks.append(cand)
        h100_gbs64 = [r for r in g[HW_MODAL_H100_STRICT] if int(r["config"]["global_batch_size"]) >= 64]
        h100_pick = best_run(h100_gbs64 or g[HW_MODAL_H100_STRICT], run_measured_sps)
        picks = tpu_picks + ([h100_pick] if h100_pick else [])
        for r in picks:
            c = r["config"]
            s = r["summary"]
            gbs = max(1, int(c["global_batch_size"]))
            total_ms = float(s["steady_median_step_s"]) * 1000.0 / gbs
            opt_ms = float(s["steady_opt_s"]) * 1000.0 / gbs
            fb_ms = float(s["steady_fwd_bwd_s"]) * 1000.0 / gbs
            # Normalize slightly when median(step) < median(fb) + median(opt)
            if fb_ms + opt_ms > total_ms:
                fb_ms = max(0.0, total_ms - opt_ms)
            other_ms = max(0.0, total_ms - fb_ms - opt_ms)
            opt_pct = (opt_ms / total_ms * 100.0) if total_ms > 0 else 0.0
            hw_tag = "TPU" if classify_hardware(r) == HW_TPU_V6E else "H100"
            mode_tag = "Compile" if c.get("compile") else ("Flash" if "flash" in str(c.get("mode", "")) else "Eager")
            label = f"{t_lbl} · {hw_tag} {mode_tag} MB={c['micro_batch_size']} GBS={gbs}"
            lat_rows.append((label, fb_ms, opt_ms, other_ms, opt_pct))

    if lat_rows:
        y = np.arange(len(lat_rows))
        labels = [row[0] for row in lat_rows]
        fb_vals = np.array([row[1] for row in lat_rows])
        opt_vals = np.array([row[2] for row in lat_rows])
        oth_vals = np.array([row[3] for row in lat_rows])
        totals = fb_vals + opt_vals + oth_vals
        opt_pcts = [row[4] for row in lat_rows]

        ax_lat.barh(y, fb_vals, height=0.62, color="#0f6b4c", edgecolor="#222222", linewidth=0.4, label="Fwd + Bwd")
        ax_lat.barh(y, opt_vals, left=fb_vals, height=0.62, color="#b85c28", edgecolor="#222222", linewidth=0.4, label="Optimizer Step")
        ax_lat.barh(y, oth_vals, left=fb_vals + opt_vals, height=0.62, color="#b0a898", edgecolor="#222222", linewidth=0.4, label="Data / Sync")

        xmax = float(np.max(totals)) * 1.28 if len(totals) else 100.0
        ax_lat.set_xlim(0, xmax)
        for yi, tot, op in zip(y, totals, opt_pcts):
            ax_lat.text(tot + xmax * 0.014, yi, f"{tot:,.0f} ms ({op:.1f}% opt)", va="center", ha="left", fontsize=7.6, color="#222222")

        ax_lat.set_yticks(y)
        ax_lat.set_yticklabels(labels, fontsize=7.8)
        ax_lat.invert_yaxis()
        ax_lat.set_xlabel("Steady-State Latency per Sample (ms / sample, lower is faster)", fontsize=9.2)
        ax_lat.set_title("Per-Sample Latency Breakdown: Fwd+Bwd vs Optimizer", fontsize=10.5, fontweight="bold")
        ax_lat.legend(fontsize=7.8, loc="lower right", frameon=True)
        ax_lat.grid(True, axis="x", alpha=0.3, linestyle="--")
        ax_lat.spines["top"].set_visible(False)
        ax_lat.spines["right"].set_visible(False)

    fig.suptitle("Alpamayo 2 Edge (2.6B VLA) Performance & Latency Scaling: Cloud TPU v6e-1 vs Strict H100 80GB", fontsize=11.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_dir / "robotics_vs_av_comparison.png", dpi=160)
    plt.close(fig)


def plot_results(results: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_task = group_results_by_task(results)

    if TASK_ROBOTICS_1CAM in by_task:
        _plot_task_figures(
            by_task[TASK_ROBOTICS_1CAM],
            out_dir,
            loss_filename="loss_curves.png",
            cost_filename="cost_comparison.png",
            title_prefix="Alpamayo 2 Edge Robotics (2.6B VLA)",
        )
    elif results:
        first_task = next(iter(by_task))
        _plot_task_figures(
            by_task[first_task],
            out_dir,
            loss_filename="loss_curves.png",
            cost_filename="cost_comparison.png",
            title_prefix=f"Alpamayo 2 Edge ({TASK_SHORT_LABELS.get(first_task, first_task)})",
        )

    if TASK_AV_6CAM in by_task:
        _plot_task_figures(
            by_task[TASK_AV_6CAM],
            out_dir,
            loss_filename="av6cam_loss_curves.png",
            cost_filename="av6cam_cost_comparison.png",
            title_prefix="Alpamayo 2 Edge 6-Camera AV",
        )

    if len(by_task) > 1:
        _plot_cross_task_comparison(by_task, out_dir)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    args = p.parse_args()

    results = load_results(args.results_dir)
    if not results:
        raise SystemExit(f"No result JSONs found in {args.results_dir}")
    md = render_report(results)
    (args.results_dir / "report.md").write_text(md, encoding="utf-8")
    plot_results(results, args.results_dir)
    print(md)


if __name__ == "__main__":
    main()
