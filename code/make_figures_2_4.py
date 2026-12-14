"""Figures 2-4 for the AA external validation manuscript.
Inputs (locked): L7 external predictions, L5 reference standard, SAP v2 tables T2/T3/T4.
Run: python3 make_figures_2_4.py <public_release_folder> <sap_v2_analysis_output_folder>"""
import sys, pathlib
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

data = pathlib.Path(sys.argv[1]); tables = pathlib.Path(sys.argv[2]); out = pathlib.Path(__file__).parent
# data: the public release folder; tables: the output folder of sap_v2_analysis.py run on the public files
ref = pd.read_csv(data / "reference_standard.csv", dtype=str)
pred = pd.read_csv(data / "model_predictions_external.csv").drop(columns=["center"])
df = ref.merge(pred, on="image_id", how="left")
T2 = pd.read_csv(tables / "T2_performance.csv")
T3 = pd.read_csv(tables / "T3_AI_vs_expert_agreement.csv")
T4 = pd.read_csv(tables / "T4_AI_vs_students.csv")

TH = {"black_dots": 0.3139805495738983, "broken_hairs": 0.14520634710788727, "yellow_dots": 0.09493124485015869}
SIGN = {"black_dots": "Black dots", "broken_hairs": "Broken hairs", "yellow_dots": "Yellow dots"}
CEN = {"center2": "Centre 2", "EXT01": "Centre 3"}
COL = {"center2": "#2F6DB5", "EXT01": "#D9822B"}

plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
    "axes.linewidth": 0.8, "lines.linewidth": 1.4, "savefig.dpi": 400, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42})

def sub(c, s):
    d = df[(df.center == c) & (df[s].isin(["0", "1"]))]
    return d[s].astype(int).values, d[f"{s}_score"].values

def t2(c, s, m): return T2[(T2.center == c) & (T2.sign == s) & (T2.metric == m)].iloc[0]

# Methods: fig2_roc.png
# 1. Index images from both external centres, with the locked consensus reference standard; unresolved and unreadable labels excluded per sign.
# 2. ROC curve of the frozen model's predicted probability for each sign and centre (scikit-learn roc_curve).
# 3. Filled circles: the model at the frozen validation-derived threshold; crosses: pooled medical-student operating point (sensitivity, specificity) against the same reference.
# 4. AUROC point estimates from the prespecified analysis table T2 (95% CIs in the caption).
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75), sharey=True)
for ax, s in zip(axs, SIGN):
    for c in CEN:
        y, p = sub(c, s); fpr, tpr, _ = roc_curve(y, p)
        a = t2(c, s, "AUROC")
        ax.plot(fpr, tpr, color=COL[c], label=f"{CEN[c]}  {a.estimate:.3f}")
        se, sp = t2(c, s, "sensitivity").estimate, t2(c, s, "specificity").estimate
        ax.plot(1 - sp, se, "o", ms=5, color=COL[c], mec="white", mew=0.6, zorder=4)
        st = T4[(T4.center == c) & (T4.sign == s)].set_index("measure").estimate
        ax.plot(1 - st["students_specificity"], st["students_sensitivity"], "x", ms=5.5, mew=1.4, color=COL[c], zorder=4)
    ax.plot([0, 1], [0, 1], ls=":", lw=0.8, color="0.6")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
    ax.set_title(SIGN[s]); ax.set_xlabel("1 − specificity")
    ax.legend(loc="lower right", title="AUROC", title_fontsize=8, handlelength=1.0, borderaxespad=0.1)
axs[0].set_ylabel("Sensitivity")
h = [plt.Line2D([], [], marker="o", ls="", color="0.3", ms=5), plt.Line2D([], [], marker="x", ls="", color="0.3", ms=5.5, mew=1.4)]
fig.legend(h, ["Model at frozen threshold", "Medical students"], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout(w_pad=0.8)
fig.savefig(out / "fig2_roc.png"); plt.close(fig)

# Methods: fig3_calibration.png
# 1. Same images and reference standard as Figure 2.
# 2. Predicted probabilities grouped into ten equal-count bins per sign and centre; points show mean predicted probability against observed proportion positive.
# 3. Dotted diagonal: perfect calibration. Calibration slope from logistic recalibration (table T2) given in each legend entry.
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75), sharey=True)
for ax, s in zip(axs, SIGN):
    ax.plot([0, 1], [0, 1], ls=":", lw=0.8, color="0.6")
    for c in CEN:
        y, p = sub(c, s)
        bins = pd.qcut(p, 10, labels=False, duplicates="drop")
        g = pd.DataFrame({"y": y, "p": p, "b": bins}).groupby("b").mean()
        sl = t2(c, s, "calibration_slope").estimate
        ax.plot(g.p, g.y, "-o", ms=3.5, color=COL[c], label=f"{CEN[c]}  slope {sl:.2f}")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
    ax.set_title(SIGN[s]); ax.set_xlabel("Predicted probability")
    ax.legend(loc="upper left" if s == "broken_hairs" else "lower right", handlelength=1.2, borderaxespad=0.2)
axs[0].set_ylabel("Observed proportion positive")
fig.tight_layout(w_pad=0.8)
fig.savefig(out / "fig3_calibration.png"); plt.close(fig)

# Methods: fig4_delta_kappa.png
# 1. Delta kappa = mean(kappa model-expert 1, kappa model-expert 2) minus kappa expert 1-expert 2, per sign and centre (table T3).
# 2. Error bars: patient-level bootstrap 95% CI (2000 resamples).
# 3. Shaded band: below the prespecified comparability margin of -0.10; solid line at 0.
rows = [(s, c) for s in SIGN for c in CEN]
fig, ax = plt.subplots(figsize=(3.5, 2.9))
ax.axvspan(-0.35, -0.10, color="0.92", lw=0)
ax.axvline(0, color="0.3", lw=0.8); ax.axvline(-0.10, color="0.5", lw=0.8, ls="--")
for i, (s, c) in enumerate(rows):
    r = T3[(T3.center == c) & (T3.sign == s) & (T3.measure == "delta_kappa")].iloc[0]
    yv = {"black_dots": 4, "broken_hairs": 2, "yellow_dots": 0}[s] + (0.3 if c == "center2" else -0.3)
    ax.errorbar(r.estimate, yv, xerr=[[r.estimate - r.ci_low], [r.ci_high - r.estimate]], fmt="o", ms=4.5, color=COL[c], capsize=0, lw=1.2)
ticks = [4, 2, 0]
ax.set_yticks(ticks); ax.set_yticklabels(list(SIGN.values()), fontsize=9)
ax.tick_params(axis="y", length=0)
ax.set_xlim(-0.35, 0.20); ax.set_xlabel("Δκ (model–expert minus expert–expert)")
ax.set_ylim(-1.0, 4.8)
ax.text(-0.34, -0.95, "Comparability\nnot shown", ha="left", va="bottom", fontsize=7, color="0.35")
fig.legend([plt.Line2D([], [], marker="o", ls="", color=COL[c]) for c in CEN], list(CEN.values()), loc="upper center", ncol=2, bbox_to_anchor=(0.6, 1.04), handletextpad=0.2)
ax.spines["left"].set_visible(False)
fig.tight_layout()
fig.savefig(out / "fig4_delta_kappa.png"); plt.close(fig)
print("done")
