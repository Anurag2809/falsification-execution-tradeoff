from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = Path(__file__).resolve().parent / "figures"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# Colorblind-safe Okabe-Ito palette
COLORS = {
    "gray": "#6C757D",
    "red": "#D55E00",
    "orange": "#E69F00",
    "blue": "#0072B2",
    "green": "#009E73",
    "purple": "#CC79A7",
    "navy": "#1D3557",
}


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_ood_horizon() -> None:
    data = json.loads(
        (REPO_ROOT / "ood_falsification_transfer" / "results" / "run_live_latest.json").read_text(encoding="utf-8")
    )
    ks = [str(k) for k in data["ks_evaluated"]]
    x = np.arange(len(ks))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=True)
    specs = [
        ("untuned_base", "Untuned Base Model", COLORS["gray"], "o--"),
        ("lexical_trigger", "Lexical-Trigger LoRA (I > 0)", COLORS["red"], "s:"),
        ("zero_mi_direct_json", "Zero-MI Direct-JSON LoRA", COLORS["orange"], "^-."),
        ("zero_mi_row_scan", "Zero-MI Row-Scan Trace LoRA", COLORS["blue"], "D-"),
    ]
    titles = [
        ("qwen25_3b", "Qwen2.5-3B-Instruct (4-bit)"),
        ("llama32_3b", "Llama-3.2-3B-Instruct (4-bit)"),
    ]

    for ax, (m_key, m_title) in zip(axes, titles):
        regimes = data["models"][m_key]["regimes"]
        for r_key, label, col, style in specs:
            ys = [regimes[r_key]["dilution_by_k"][k]["exact_attribution_recall"] * 100.0 for k in ks]
            ax.plot(x, ys, style, color=col, linewidth=2.2, markersize=6.5, label=label)
        # Mark training horizon boundary between k=8 and k=16 (k_train_max = 12)
        ax.axvline(2.5, color="#444444", linestyle="--", linewidth=1.1, alpha=0.7)
        ax.text(
            2.58,
            78.0,
            "Extrapolation\n(k > k_train=12)",
            fontsize=8,
            color="#333333",
            va="top",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
        ax.set_xticks(x)
        ax.set_xticklabels([f"k={k}" for k in ks])
        ax.set_ylim(-4, 114)
        ax.set_title(m_title, fontweight="bold", pad=10)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    axes[0].set_ylabel("OOD Exact Attribution Recall (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=True,
    )
    fig.suptitle(
        "Out-of-Domain Falsification Transfer & Horizon Extrapolation (N = 30 Scientific Worlds)",
        fontweight="bold",
        y=1.14,
    )
    fig.tight_layout()
    _save(fig, "fig1_ood_horizon_transfer")


def plot_fig2_reverse_degradation() -> None:
    data = json.loads(
        (REPO_ROOT / "reverse_execution_degradation" / "results" / "run_live_latest.json").read_text(encoding="utf-8")
    )
    steps = [str(s) for s in data["checkpoints"]]
    x = np.arange(len(steps))

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), sharey=True)
    panels = [
        ("qwen25_7b", "Qwen2.5-7B-Instruct (4-bit)"),
        ("qwen25_3b", "Qwen2.5-3B-Instruct (4-bit)"),
        ("llama32_3b", "Llama-3.2-3B-Instruct (4-bit)"),
    ]

    for ax, (m_key, m_title) in zip(axes, panels):
        ckpts = data["models"][m_key]["checkpoints"]
        gw_code = [ckpts[s]["groundwork_execution"]["python_pass_at_1"] * 100.0 for s in steps]
        gw_cons = [ckpts[s]["groundwork_execution"]["consensus_summary_acc"] * 100.0 for s in steps]
        fals_k0 = [ckpts[s]["falsification_by_k"]["0"]["exact_attribution_recall"] * 100.0 for s in steps]
        fals_k4 = [ckpts[s]["falsification_by_k"]["4"]["exact_attribution_recall"] * 100.0 for s in steps]
        fals_k8 = [ckpts[s]["falsification_by_k"]["8"]["exact_attribution_recall"] * 100.0 for s in steps]

        ax.plot(x, gw_code, "o-", color=COLORS["green"], linewidth=2.1, label="Python Coding pass@1")
        ax.plot(x, gw_cons, "s--", color=COLORS["navy"], linewidth=2.0, label="Majority Summary Acc.")
        ax.plot(x, fals_k0, "^-", color=COLORS["orange"], linewidth=2.0, label="Falsification Recall (k=0)")
        ax.plot(x, fals_k4, "D-", color=COLORS["red"], linewidth=2.2, label="Falsification Recall (k=4)")
        ax.plot(x, fals_k8, "v:", color=COLORS["purple"], linewidth=2.0, label="Falsification Recall (k=8)")

        ax.set_xticks(x)
        ax.set_xticklabels([f"Step {s}" for s in steps])
        ax.set_ylim(-4, 114)
        ax.set_title(m_title, fontweight="bold", pad=10)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Accuracy / Recall (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=5,
        frameon=True,
    )
    fig.suptitle(
        "Reverse Causal Test: Convergent Ground-Work SFT Erodes Falsification Sensitivity",
        fontweight="bold",
        y=1.14,
    )
    fig.tight_layout()
    _save(fig, "fig2_reverse_execution_degradation")


def plot_fig3_pareto_interference() -> None:
    data = json.loads(
        (REPO_ROOT / "pareto_interference_tradeoff" / "results" / "run_live_latest.json").read_text(encoding="utf-8")
    )
    regime_order = [
        ("base", "Untuned\nBase"),
        ("execution_only", "Execution\nLoRA"),
        ("falsification_only", "Falsification\nLoRA"),
        ("joint_mixed_equal_compute", "Joint Mixed\n(140 steps)"),
        ("joint_mixed_equal_exposure", "Joint Mixed\n(280 steps)"),
        ("gated_base_plus_fals", "Gated Base +\nFals. LoRA"),
    ]
    x = np.arange(len(regime_order))
    width = 0.19

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), sharey=True)
    models = [
        ("qwen25_3b", "Qwen2.5-3B-Instruct (4-bit)"),
        ("llama32_3b", "Llama-3.2-3B-Instruct (4-bit)"),
    ]

    for ax, (m_key, m_title) in zip(axes, models):
        regs = dict(data["models"][m_key]["regimes"])
        # Gated Base (for Ground-Work) + Falsification LoRA (for Research): zero extra adapter training, <3ms toggle
        regs["gated_base_plus_fals"] = {
            "groundwork": regs["base"]["groundwork"],
            "research": regs["falsification_only"]["research"],
        }
        code_vals = [regs[rk]["groundwork"]["python_coding_pass_at_1"] * 100.0 for rk, _ in regime_order]
        maj_vals = [regs[rk]["groundwork"]["majority_consensus_acc"] * 100.0 for rk, _ in regime_order]
        fals_vals = [regs[rk]["research"]["falsification_attr_recall"] * 100.0 for rk, _ in regime_order]
        zinv_vals = [regs[rk]["research"]["zero_shift_invariant_specificity"] * 100.0 for rk, _ in regime_order]

        ax.bar(x - 1.5 * width, code_vals, width, color=COLORS["green"], label="Python Coding pass@1 (N=24)")
        ax.bar(x - 0.5 * width, maj_vals, width, color=COLORS["orange"], label=">80% Majority Rule (N=24)")
        ax.bar(x + 0.5 * width, fals_vals, width, color=COLORS["blue"], label="100% Falsification Recall (N=24)")
        ax.bar(x + 1.5 * width, zinv_vals, width, color=COLORS["purple"], label="Zero-Shift Specificity (N=16)")

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in regime_order], fontsize=8.4)
        ax.set_ylim(0, 114)
        ax.set_title(m_title, fontweight="bold", pad=10)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Accuracy / Specificity (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=True,
    )
    fig.suptitle(
        "Execution vs. Falsification Interference Across Weight Regimes & Adapter Gating",
        fontweight="bold",
        y=1.13,
    )
    fig.tight_layout()
    _save(fig, "fig3_pareto_interference_frontier")


def plot_fig4_paraphrased_scaling() -> None:
    data = json.loads(
        (REPO_ROOT / "paraphrased_horizon_scaling" / "results" / "run_live_latest.json").read_text(encoding="utf-8")
    )
    ks = [str(k) for k in data["ks"]]
    x = np.arange(len(ks))
    naive = [data["naive_symbolic_string_rule"][k]["balanced_accuracy"] * 100.0 for k in ks]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=True)
    models = [
        ("qwen25_3b", "Qwen2.5-3B-Instruct (4-bit)"),
        ("llama32_3b", "Llama-3.2-3B-Instruct (4-bit)"),
    ]

    for ax, (m_key, m_title) in zip(axes, models):
        mdata = data["models"][m_key]
        base_y = [mdata["untuned_base_e2e"][k]["balanced_accuracy"] * 100.0 for k in ks]
        lora_y = [mdata["ood_falsification_lora_e2e"][k]["balanced_accuracy"] * 100.0 for k in ks]
        decomp_base_y = [mdata["decomposed_base_plus_ledger"][k]["balanced_accuracy"] * 100.0 for k in ks]
        decomp_lora_y = [mdata["decomposed_lora_plus_ledger"][k]["balanced_accuracy"] * 100.0 for k in ks]

        ax.plot(x, naive, "x:", color=COLORS["red"], linewidth=1.9, markersize=7, label="Exact-String Rule (!=)")
        ax.plot(x, base_y, "o--", color=COLORS["gray"], linewidth=2.0, markersize=6, label="Untuned Base (End-to-End)")
        ax.plot(x, lora_y, "D-", color=COLORS["blue"], linewidth=2.2, markersize=6.5, label="OOD Falsification LoRA (End-to-End)")
        ax.plot(x, decomp_base_y, "s-.", color=COLORS["orange"], linewidth=2.0, markersize=6, label="Pairwise Base + Symbolic OR-Ledger")
        ax.plot(x, decomp_lora_y, "^-", color=COLORS["green"], linewidth=2.2, markersize=6.5, label="Pairwise LoRA + Symbolic OR-Ledger")

        ax.set_xticks(x)
        ax.set_xticklabels([f"k={k}" for k in ks])
        ax.set_ylim(0, 114)
        ax.set_title(m_title, fontweight="bold", pad=10)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Balanced Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=True,
    )
    fig.suptitle(
        "Paraphrased Science Field Logs (N = 32): In-Context Falsification LoRA vs. Symbolic Error Compounding",
        fontweight="bold",
        y=1.16,
    )
    fig.tight_layout()
    _save(fig, "fig4_paraphrased_logs_scaling")


def main() -> None:
    plot_fig1_ood_horizon()
    plot_fig2_reverse_degradation()
    plot_fig3_pareto_interference()
    plot_fig4_paraphrased_scaling()
    print(f"Generated all 4 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
