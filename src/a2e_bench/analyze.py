"""Aggregate H100 and TPU v6e benchmark results into comparison tables and plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from a2e_bench.pricing import (
    OFFICIAL_FULL_SFT_SAMPLES,
    TPU_V6E_1_TIERS,
    TPU_V6E_4_TIERS,
    cost_per_1k_samples,
    modal_h100_tiers,
    projected_full_sft_cost,
)


def load_results(results_dir: Path) -> list[dict]:
    out = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "summary" in data and "steps" in data:
            out.append(data)
    return out


def render_report(results: list[dict]) -> str:
    lines = [
        "# Alpamayo 2 Edge for Robotics (2.6B VLA): TPU v6e vs Modal H100 Finetuning Cost Report",
        "",
        "Model: `nvidia/Alpamayo2-Edge-Robotics` (`633166207f038c0f2f986b98bb2237e081f07c0d`, 2.6B VLA, BF16 compute + FP32 master weights, 16 unreached tensors frozen).",
        "",
        "## Measured Runs",
        "",
        "| Run | Hardware | Mode | Opt | Grad Ckpt | MB / GBS | Compile/1st step (s) | Steady step (s) | Fwd+Bwd (s) | Opt (s) | Steady samp/s | Loss (start → end) | Peak Mem (GiB) |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for r in results:
        c = r["config"]
        s = r["summary"]
        hw = r["hardware"]
        mem = hw.get("peak_mem_reserved_gib", hw.get("peak_mem_allocated_gib", "-"))
        lines.append(
            f"| `{r['run_name']}` | {hw.get('device_name', hw['backend'])} | `{c['mode']}` | `{c['optimizer']}` | "
            f"{'yes' if c['grad_ckpt'] else 'no'} | {c['micro_batch_size']} / {c['global_batch_size']} | "
            f"{s['first_step_s']:.2f} | {s['steady_median_step_s']:.2f} | {s['steady_fwd_bwd_s']:.2f} | "
            f"{s['steady_opt_s']:.2f} | **{s['steady_samples_per_s']:.2f}** | "
            f"{s['initial_loss']:.4f} → {s['final_loss']:.4f} | {mem} |"
        )

    best_h100 = max(
        (r for r in results if r["config"]["backend"] == "cuda"),
        key=lambda r: r["summary"]["steady_samples_per_s"],
        default=None,
    )
    best_tpu = max(
        (r for r in results if r["config"]["backend"] == "tpu"),
        key=lambda r: r["summary"]["steady_samples_per_s"],
        default=None,
    )

    lines += [
        "",
        "## Cost Comparison (Measured Steady-State Throughput)",
        "",
        f"Full official SFT run (`sft_indoor.yaml`) = **2,000 updates × 1,024 samples = {OFFICIAL_FULL_SFT_SAMPLES:,} sample-passes**.",
        "",
        "| Platform & Pricing Tier | $/hr | Measured samp/s | $/1k samples | Projected Full SFT (hrs, 1 unit) | Projected Full SFT ($) | Source |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    if best_tpu:
        tpu_sps = best_tpu["summary"]["steady_samples_per_s"]
        chips = int(best_tpu["hardware"].get("chips", 1))
        tiers = TPU_V6E_4_TIERS if chips == 4 else TPU_V6E_1_TIERS
        for t in tiers:
            c1k = cost_per_1k_samples(t.hourly_usd, tpu_sps)
            hrs, usd = projected_full_sft_cost(t.hourly_usd, tpu_sps)
            lines.append(
                f"| **{t.platform} — {t.tier}** | ${t.hourly_usd:.3f} | {tpu_sps:.2f} | **${c1k:.4f}** | {hrs:.1f} h | **${usd:,.0f}** | {t.source} |"
            )

    if best_h100:
        h100_sps = best_h100["summary"]["steady_samples_per_s"]
        for t in modal_h100_tiers(cpu_cores=8, ram_gib=64, gpus=1):
            c1k = cost_per_1k_samples(t.hourly_usd, h100_sps)
            hrs, usd = projected_full_sft_cost(t.hourly_usd, h100_sps)
            lines.append(
                f"| **{t.platform} — {t.tier}** | ${t.hourly_usd:.3f} | {h100_sps:.2f} | **${c1k:.4f}** | {hrs:.1f} h | **${usd:,.0f}** | {t.source} |"
            )

    if best_h100 and best_tpu:
        h100_sps = best_h100["summary"]["steady_samples_per_s"]
        tpu_sps = best_tpu["summary"]["steady_samples_per_s"]
        chips = int(best_tpu["hardware"].get("chips", 1))
        tpu_spot_hr = 0.671 * chips
        tpu_flex_hr = 1.350 * chips
        tpu_od_hr = 2.700 * chips
        h100_gpu_hr = 3.9492
        h100_ctr_hr = modal_h100_tiers(8, 64, 1)[1].hourly_usd

        def ratio(t_hr: float, g_hr: float) -> str:
            r = cost_per_1k_samples(t_hr, tpu_sps) / cost_per_1k_samples(g_hr, h100_sps)
            return f"{r:.2f}x ({(1 - r) * 100:+.0f}%)" if r < 1 else f"{r:.2f}x ({(r - 1) * 100:+.0f}%)"

        lines += [
            "",
            "### Headline TPU / H100 Cost Ratios (`< 1.0x` means TPU is cheaper)",
            "",
            f"- **Best TPU run (`{best_tpu['run_name']}`)**: `{tpu_sps:.2f}` samp/s vs **Best H100 run (`{best_h100['run_name']}`)**: `{h100_sps:.2f}` samp/s (speed ratio TPU/H100 = **{tpu_sps / h100_sps:.2f}x**)",
            f"- **TPU Spot vs Modal H100 (GPU-only)**: {ratio(tpu_spot_hr, h100_gpu_hr)}",
            f"- **TPU Spot vs Modal H100 (Container 8c/64G)**: {ratio(tpu_spot_hr, h100_ctr_hr)}",
            f"- **TPU Flex-start vs Modal H100 (GPU-only)**: {ratio(tpu_flex_hr, h100_gpu_hr)}",
            f"- **TPU On-demand vs Modal H100 (GPU-only)**: {ratio(tpu_od_hr, h100_gpu_hr)}",
            "",
        ]
    return "\n".join(lines)


def plot_results(results: list[dict], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. Loss curves
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for r in results:
        xs = [s["step"] for s in r["steps"]]
        ys = [s["loss"] for s in r["steps"]]
        ls = "-" if r["config"]["backend"] == "tpu" else "--"
        ax.plot(xs, ys, marker="o", markersize=3.5, linestyle=ls, label=r["run_name"])
    ax.set(title="Alpamayo 2 Edge Robotics SFT: Flow-Matching Loss", xlabel="Optimizer Step", ylabel="MSE Loss (FP32)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "loss_curves.png", dpi=140)
    plt.close(fig)

    # 2. Cost per 1k samples bar chart
    best_h100 = max((r for r in results if r["config"]["backend"] == "cuda"), key=lambda r: r["summary"]["steady_samples_per_s"], default=None)
    best_tpu = max((r for r in results if r["config"]["backend"] == "tpu"), key=lambda r: r["summary"]["steady_samples_per_s"], default=None)
    if best_h100 and best_tpu:
        chips = int(best_tpu["hardware"].get("chips", 1))
        t_sps = best_tpu["summary"]["steady_samples_per_s"]
        g_sps = best_h100["summary"]["steady_samples_per_s"]
        h100_tiers = modal_h100_tiers(8, 64, 1)
        bars = [
            (f"TPU v6e-{chips}\nSpot", cost_per_1k_samples(0.671 * chips, t_sps), "#1a73e8"),
            (f"TPU v6e-{chips}\nFlex-start", cost_per_1k_samples(1.350 * chips, t_sps), "#4285f4"),
            (f"TPU v6e-{chips}\nOn-demand", cost_per_1k_samples(2.700 * chips, t_sps), "#8ab4f8"),
            ("Modal H100\nGPU-only", cost_per_1k_samples(h100_tiers[0].hourly_usd, g_sps), "#76b900"),
            ("Modal H100\nContainer", cost_per_1k_samples(h100_tiers[1].hourly_usd, g_sps), "#4f7a00"),
        ]
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        labels, vals, colors = zip(*bars)
        rects = ax.bar(labels, vals, color=colors, width=0.6)
        for rect, v in zip(rects, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v, f"${v:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set(title="Alpamayo 2 Edge Robotics Finetuning Cost ($ / 1,000 samples)", ylabel="USD per 1,000 sample-passes")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "cost_comparison.png", dpi=140)
        plt.close(fig)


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
