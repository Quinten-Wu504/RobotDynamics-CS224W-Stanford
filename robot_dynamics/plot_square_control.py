"""Regenerate the README control figures from the published simulator summaries."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter


POLICIES = (
    ("bc_rnn", "BC-RNN"),
    ("flat_gru", "Flat GRU + BC"),
    ("history_mlp", "History MLP + BC"),
    ("temporal_bc", "Temporal GNN + BC"),
)
TEAL = "#126b60"
SLATE = "#526579"
INK = "#172b3b"


def style_axis(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b7c1ca")
    ax.tick_params(axis="both", labelcolor=INK, length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e3e8ed")


def plot_policies(summary, output):
    fig, ax = plt.subplots(figsize=(8.4, 3.15))
    fig.subplots_adjust(left=0.23, right=0.95, top=0.89, bottom=0.23)
    ax.set_title("Square D1 assembly success", loc="left", weight="bold", color=INK)
    for row, (key, _) in enumerate(POLICIES):
        policy = summary["policies"][key]
        color = TEAL if key == "temporal_bc" else SLATE
        seeds = policy["per_seed_success_pct"]
        mean = policy["mean_success_pct"]
        sd = policy["seed_sd_pp"]
        # Offset points slightly so repeated rates remain visible.
        offsets = [row - 0.12 - 0.07 * i for i in range(len(seeds))]
        ax.scatter(seeds, offsets, s=20, c=color, alpha=0.68, linewidths=0)
        ax.errorbar(
            mean, row + 0.05, xerr=sd, fmt="D", color=color, capsize=3, markersize=5
        )
        ax.text(87, row, f"{mean:.1f}%", va="center", color=color, weight="bold")
    ax.set(
        yticks=list(range(len(POLICIES))),
        yticklabels=[name for _, name in POLICIES],
        ylim=(len(POLICIES) - 0.55, -0.6),
        xlim=(0, 100),
    )
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.xaxis.set_major_locator(MultipleLocator(20))
    style_axis(ax)
    fig.text(
        0.23,
        0.055,
        "Small dots show individual seeds. The diamond and bar show mean ± seed SD.",
        color=SLATE,
        size=9,
    )
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


def plot_reranking(formal, shared, output):
    comparison = next(
        row
        for row in shared["paired"]
        if row["difference"] == "rerank minus temporal_bc"
    )
    contrasts = (
        ("Shared BC scenes", comparison),
        ("Independent scenes", formal["paired_reranking"]),
    )
    fig, ax = plt.subplots(figsize=(8.4, 2.6))
    fig.subplots_adjust(left=0.23, right=0.95, top=0.86, bottom=0.24)
    ax.set_title("Effect of forecast reranking", loc="left", weight="bold", color=INK)
    ax.axvline(0, color="#8494a2", linewidth=1.1, linestyle="--")
    for row, (_, result) in enumerate(contrasts):
        mean = result["mean_difference_pp"]
        low, high = result["exploratory_ci95_pp"]
        ax.errorbar(
            mean,
            row,
            xerr=[[mean - low], [high - mean]],
            fmt="D",
            color=TEAL,
            capsize=4,
            markersize=6,
        )
        ax.text(
            high + 0.45, row, f"{mean:+.1f} pp", va="center", color=TEAL, weight="bold"
        )
    ax.set(
        yticks=list(range(len(contrasts))),
        yticklabels=[name for name, _ in contrasts],
        ylim=(1.55, -0.55),
        xlim=(-6, 12),
        xlabel="Change in success rate (percentage points), with paired 95% intervals",
    )
    ax.xaxis.set_major_locator(MultipleLocator(2))
    style_axis(ax)
    ax.xaxis.label.set_color(INK)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


def main():
    reports = Path(__file__).resolve().parents[1] / "reports" / "square_bc"
    formal = json.loads((reports / "formal_summary.json").read_text(encoding="utf-8"))
    shared = json.loads(
        (reports / "shared_pool_summary.json").read_text(encoding="utf-8")
    )
    plot_policies(formal, reports / "policy_success.png")
    plot_reranking(formal, shared, reports / "reranking_effect.png")


if __name__ == "__main__":
    main()
