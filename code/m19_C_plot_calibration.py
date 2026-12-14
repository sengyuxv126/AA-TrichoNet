"""Reproduce Figure S2 (M19 Part C: AA-TrichoNet calibration before vs after local recalibration).
Usage:
  python3 code/m19_C_plot_calibration.py data data/m19_exploratory results/figures
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

SIGNS = [("black_dots", "Black dots"), ("broken_hairs", "Broken hairs"), ("yellow_dots", "Yellow dots")]
CENTERS = [("center2", "Centre 2"), ("EXT01", "Centre 3 (EXT01)")]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def binned_curve(y, p, n_bins=8):
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    xs, ys = [], []
    for i in range(n_bins):
        mask = (p > edges[i]) & (p <= edges[i + 1])
        if mask.sum() >= 5:
            xs.append(float(p[mask].mean()))
            ys.append(float(y[mask].mean()))
    return np.array(xs), np.array(ys)


def main():
    if len(sys.argv) != 4:
        sys.exit("Usage: python3 code/m19_C_plot_calibration.py <data_dir> <m19_dir> <out_dir>")
    data_dir, m19_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)

    ref = pd.read_csv(os.path.join(data_dir, "reference_standard.csv"), dtype=str)
    pr = pd.read_csv(os.path.join(data_dir, "model_predictions_external.csv")).drop(columns=["center"])
    df = ref.merge(pr, on="image_id")
    recal_summ = pd.read_csv(os.path.join(m19_dir, "M19_recalibration.csv"))

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2), sharex=True, sharey=True)
    for r_i, (c_key, c_label) in enumerate(CENTERS):
        for c_i, (s_key, s_label) in enumerate(SIGNS):
            ax = axes[r_i, c_i]
            d = df[(df["center"] == c_key) & df[s_key].isin(["0", "1"])]
            y = d[s_key].astype(int).values
            p = d[f"{s_key}_score"].values

            rng = np.random.default_rng(20261214)
            oos_y_list, oos_p_list = [], []
            for _ in range(200):
                idx = rng.permutation(len(y))
                ci, ei = idx[:100], idx[100:]
                if y[ci].min() == y[ci].max():
                    continue
                m = LogisticRegression(penalty=None, max_iter=1000).fit(logit(p[ci])[:, None], y[ci])
                oos_y_list.append(y[ei])
                oos_p_list.append(m.predict_proba(logit(p[ei])[:, None])[:, 1])
            oos_y, oos_p = np.concatenate(oos_y_list), np.concatenate(oos_p_list)

            ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1.0, label="Ideal calibration")
            xf, yf = binned_curve(y, p, n_bins=8 if c_key == "center2" else 6)
            ax.plot(xf, yf, marker="o", markersize=4.5, linewidth=1.8, color="#C0392B", label="Frozen AA-TrichoNet")
            xr, yr = binned_curve(oos_y, oos_p, n_bins=10)
            ax.plot(xr, yr, marker="s", markersize=4.5, linewidth=1.8, color="#1F618D", label="Locally recalibrated (n=100)")

            row = recal_summ[(recal_summ["center"] == c_key) & (recal_summ["sign"] == s_key) & (recal_summ["n_cal"] == 100)].iloc[0]
            txt = f"Brier: {row['frozen_brier'].split(' ')[0]} → {row['recal_brier'].split(' ')[0]}\nCITL: {row['frozen_citl'].split(' ')[0]} → {row['recal_citl'].split(' ')[0]}"
            ax.text(0.04, 0.94, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.9))
            if r_i == 0:
                ax.set_title(s_label, fontsize=11, fontweight="bold", pad=8)
            if c_i == 0:
                ax.set_ylabel(f"{c_label}\nObserved proportion", fontsize=9.5, fontweight="bold")
            if r_i == 1:
                ax.set_xlabel("Predicted probability", fontsize=9.5)
            ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.grid(True, linestyle=":", alpha=0.4)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("M19 Part C: AA-TrichoNet Calibration Before vs After Local Recalibration (n_cal = 100, 200 splits)", fontsize=11.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.06, 1, 0.95])
    out_png = os.path.join(out_dir, "Figure_S2_recalibration_comparison.png")
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved Figure S2 to {out_png}")


if __name__ == "__main__":
    main()
