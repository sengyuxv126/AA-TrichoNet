"""Reproduce Figure S1 (M19 Part B: AA-TrichoNet vs PanDerm-base LP vs PanDerm-Large LP).
Usage:
  python3 code/m19_B_plot_comparison.py data/m19_exploratory results/figures
"""
import os
import re
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"AA-TrichoNet": "#0072B2", "PanDerm_base_LP": "#E69F00", "PanDerm_Large_LP": "#D55E00"}
MARKERS = {"AA-TrichoNet": "o", "PanDerm_base_LP": "s", "PanDerm_Large_LP": "^"}
LABELS = {
    "AA-TrichoNet": "AA-TrichoNet (ConvNeXt)",
    "PanDerm_base_LP": "PanDerm-base LP (ViT-B/16)",
    "PanDerm_Large_LP": "PanDerm-Large LP (ViT-L/16)",
}
STRATA = [
    ("center2", "black_dots", "Centre 2 — Black dots"),
    ("center2", "broken_hairs", "Centre 2 — Broken hairs"),
    ("center2", "yellow_dots", "Centre 2 — Yellow dots"),
    ("EXT01", "black_dots", "Centre 3 — Black dots"),
    ("EXT01", "broken_hairs", "Centre 3 — Broken hairs"),
    ("EXT01", "yellow_dots", "Centre 3 — Yellow dots"),
]
AGA_SIGNS = [("black_dots", "Black dots"), ("broken_hairs", "Broken hairs"), ("yellow_dots", "Yellow dots")]


def parse_ci(s):
    m = re.match(r"\s*([-\d.]+)\s*\(\s*([-\d.]+)\s+to\s+([-\d.]+)\s*\)", str(s))
    if not m:
        raise ValueError(f"Cannot parse CI: {s}")
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 code/m19_B_plot_comparison.py <m19_data_dir> <out_dir>")
    m19_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    comp = pd.read_csv(os.path.join(m19_dir, "M19_comparison.csv"))
    pair = pd.read_csv(os.path.join(m19_dir, "M19_paired_differences.csv"))
    aga = pd.read_csv(os.path.join(m19_dir, "M19_AGA_comparison.csv"))

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.5,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.75,
        "legend.frameon": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(180 / 25.4, 138 / 25.4), gridspec_kw={"wspace": 0.52, "hspace": 0.36})
    fig.subplots_adjust(left=0.18, right=0.97, top=0.89, bottom=0.10)

    y_pos = np.arange(len(STRATA))[::-1]
    y_labels = [lbl for _, _, lbl in STRATA]
    offsets_3 = {"AA-TrichoNet": 0.22, "PanDerm_base_LP": 0.0, "PanDerm_Large_LP": -0.22}
    offsets_2 = {"PanDerm_base_LP": 0.14, "PanDerm_Large_LP": -0.14}

    ax = axes[0, 0]
    ax.axhline(2.5, color="#CCCCCC", linewidth=0.6)
    for m in ["AA-TrichoNet", "PanDerm_base_LP", "PanDerm_Large_LP"]:
        xs, xlo, xhi, ys = [], [], [], []
        for idx, (c, s, _) in enumerate(STRATA):
            est, lo, hi = parse_ci(comp[(comp.dataset == c) & (comp.sign == s) & (comp.method == m)].iloc[0]["AUROC_CI"])
            xs.append(est); xlo.append(est - lo); xhi.append(hi - est); ys.append(y_pos[idx] + offsets_3[m])
        ax.errorbar(xs, ys, xerr=[xlo, xhi], fmt=MARKERS[m], color=COLORS[m], markersize=4.2, elinewidth=1.0, capsize=2.0, capthick=0.9, label=LABELS[m], zorder=3)
    ax.set_yticks(y_pos); ax.set_yticklabels(y_labels); ax.set_xlim(0.60, 0.98)
    ax.set_xlabel("External AUROC (95% CI)"); ax.set_title("External discrimination", fontweight="bold", pad=6)
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    ax = axes[0, 1]
    ax.axvline(0.0, color="#555555", linewidth=0.9, linestyle="--", zorder=1)
    ax.axhline(2.5, color="#CCCCCC", linewidth=0.6)
    for m in ["PanDerm_base_LP", "PanDerm_Large_LP"]:
        xs, xlo, xhi, ys = [], [], [], []
        cname = f"{m} - AA-TrichoNet"
        for idx, (c, s, _) in enumerate(STRATA):
            est, lo, hi = parse_ci(pair[(pair.dataset == c) & (pair.sign == s) & (pair.comparison == cname)].iloc[0]["diff_AUROC_CI"])
            xs.append(est); xlo.append(est - lo); xhi.append(hi - est); ys.append(y_pos[idx] + offsets_2[m])
        ax.errorbar(xs, ys, xerr=[xlo, xhi], fmt=MARKERS[m], color=COLORS[m], markersize=4.2, elinewidth=1.0, capsize=2.0, capthick=0.9, zorder=3)
    ax.set_yticks(y_pos); ax.set_yticklabels(y_labels); ax.set_xlim(-0.18, 0.08)
    ax.set_xlabel("Paired ΔAUROC vs AA-TrichoNet (95% CI)"); ax.set_title("Paired AUROC difference", fontweight="bold", pad=6)
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    ax = axes[1, 0]
    ax.axvline(0.0, color="#555555", linewidth=0.9, linestyle="--", zorder=1)
    ax.axvline(-0.10, color="#888888", linewidth=0.85, linestyle=":", zorder=1)
    ax.axhline(2.5, color="#CCCCCC", linewidth=0.6)
    for m in ["AA-TrichoNet", "PanDerm_base_LP", "PanDerm_Large_LP"]:
        xs, xlo, xhi, ys = [], [], [], []
        for idx, (c, s, _) in enumerate(STRATA):
            est, lo, hi = parse_ci(comp[(comp.dataset == c) & (comp.sign == s) & (comp.method == m)].iloc[0]["delta_kappa_CI"])
            xs.append(est); xlo.append(est - lo); xhi.append(hi - est); ys.append(y_pos[idx] + offsets_3[m])
        ax.errorbar(xs, ys, xerr=[xlo, xhi], fmt=MARKERS[m], color=COLORS[m], markersize=4.2, elinewidth=1.0, capsize=2.0, capthick=0.9, zorder=3)
    ax.set_yticks(y_pos); ax.set_yticklabels(y_labels); ax.set_xlim(-0.42, 0.16)
    ax.set_xlabel("Δκ = κ(AI, experts) − κ(R1, R2) (95% CI)"); ax.set_title("Agreement with specialists (−0.10 margin)", fontweight="bold", pad=6)
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    ax = axes[1, 1]
    x_pos = np.arange(len(AGA_SIGNS)); bar_w = 0.24
    x_off = {"AA-TrichoNet": -bar_w, "PanDerm_base_LP": 0.0, "PanDerm_Large_LP": bar_w}
    for m in ["AA-TrichoNet", "PanDerm_base_LP", "PanDerm_Large_LP"]:
        vals, ylo, yhi = [], [], []
        for s, _ in AGA_SIGNS:
            est, lo, hi = parse_ci(aga[(aga.method == m) & (aga.sign == s)].iloc[0]["image_pos_rate_CI"])
            vals.append(est * 100.0); ylo.append((est - lo) * 100.0); yhi.append((hi - est) * 100.0)
        xs = x_pos + x_off[m]
        ax.bar(xs, vals, width=bar_w * 0.90, color=COLORS[m], alpha=0.85, edgecolor="#222222", linewidth=0.5, zorder=3)
        ax.errorbar(xs, vals, yerr=[ylo, yhi], fmt="none", ecolor="#222222", elinewidth=0.85, capsize=2.0, capthick=0.8, zorder=4)
    ax.set_xticks(x_pos); ax.set_xticklabels([lbl for _, lbl in AGA_SIGNS]); ax.set_ylim(0, 38)
    ax.set_ylabel("AGA image positive rate, % (95% CI)"); ax.set_xlabel("Trichoscopy sign (AGA control, n = 250)")
    ax.set_title("Non-AA specificity & AA vs AGA AUROC", fontweight="bold", pad=6)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax.text(
        0.04, 0.95,
        "AA (341) vs AGA (250) AUROC\nmax(black dots, broken hairs):\n  AA-TrichoNet: 0.874\n  PanDerm-Large: 0.800\n  PanDerm-base: 0.781",
        transform=ax.transAxes, va="top", ha="left", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FAFAFA", edgecolor="#CCCCCC", linewidth=0.6), zorder=5,
    )

    for ax_i, lbl in zip(axes.flat, ["a", "b", "c", "d"]):
        ax_i.text(-0.06, 1.07, lbl, transform=ax_i.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="right")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 0.985), frameon=False, handletextpad=0.5, columnspacing=1.4)

    out_base = os.path.join(out_dir, "Figure_S1_foundation_model_comparison")
    fig.savefig(f"{out_base}.pdf")
    fig.savefig(f"{out_base}.png", dpi=300)
    plt.close(fig)
    print(f"Saved Figure S1 to {out_base}.pdf/.png")


if __name__ == "__main__":
    main()
