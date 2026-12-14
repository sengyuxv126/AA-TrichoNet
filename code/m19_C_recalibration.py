"""M19 Part C (post hoc exploratory): Local logistic recalibration of frozen AA-TrichoNet.
Per centre x sign: sample n_cal evaluable examinations as a local calibration set, fit logistic
recalibration (intercept + slope) and re-estimate the Youden threshold; evaluate on the held-out
examinations against frozen AA-TrichoNet and against an out-of-sample calibration-set prevalence
benchmark. 200 random splits, seed 20261214; n_cal = 100 (primary) and 50 (sensitivity).

Usage:
  python3 code/m19_C_recalibration.py data results/m19
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

SIGNS = ["black_dots", "broken_hairs", "yellow_dots"]
TH = {
    "black_dots": 0.3139805495738983,
    "broken_hairs": 0.14520634710788727,
    "yellow_dots": 0.09493124485015869,
}


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def citl(y, p):
    z = logit(p)
    return float(
        minimize_scalar(
            lambda a: -np.mean(y * np.log(sigmoid(a + z) + 1e-12) + (1 - y) * np.log(1 - sigmoid(a + z) + 1e-12)),
            bounds=(-15, 15),
            method="bounded",
        ).x
    )


def slope(y, p):
    return float(LogisticRegression(penalty=None, max_iter=1000).fit(logit(p)[:, None], y).coef_[0, 0])


def sens_spec(y, yhat):
    return float(yhat[y == 1].mean()), float(1.0 - yhat[y == 0].mean())


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 code/m19_C_recalibration.py <data_dir> <out_dir>")
    data_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    ref = pd.read_csv(os.path.join(data_dir, "reference_standard.csv"), dtype=str)
    pr = pd.read_csv(os.path.join(data_dir, "model_predictions_external.csv")).drop(columns=["center"])
    df = ref.merge(pr, on="image_id")

    rows = []
    for c in ["center2", "EXT01"]:
        for s in SIGNS:
            d = df[(df["center"] == c) & df[s].isin(["0", "1"])]
            y = d[s].astype(int).values
            p = d[f"{s}_score"].values
            for ncal in [100, 50]:
                rng = np.random.default_rng(20261214)
                for b in range(200):
                    idx = rng.permutation(len(y))
                    ci, ei = idx[:ncal], idx[ncal:]
                    if y[ci].min() == y[ci].max():
                        continue
                    m = LogisticRegression(penalty=None, max_iter=1000).fit(logit(p[ci])[:, None], y[ci])
                    pr2 = m.predict_proba(logit(p[ei])[:, None])[:, 1]
                    fpr, tpr, thr = roc_curve(y[ci], p[ci])
                    t_new = float(thr[np.argmax(tpr - fpr)])
                    ye, pe = y[ei], p[ei]
                    se0, sp0 = sens_spec(ye, pe >= TH[s])
                    se1, sp1 = sens_spec(ye, pe >= t_new)
                    rows.append(
                        dict(
                            center=c,
                            sign=s,
                            n_cal=ncal,
                            split=b,
                            n_eval=len(ei),
                            frozen_citl=citl(ye, pe),
                            frozen_slope=slope(ye, pe),
                            frozen_brier=float(np.mean((pe - ye) ** 2)),
                            recal_citl=citl(ye, pr2),
                            recal_slope=slope(ye, pr2),
                            recal_brier=float(np.mean((pr2 - ye) ** 2)),
                            prevalence_brier=float(np.mean((y[ci].mean() - ye) ** 2)),
                            frozen_sens=se0,
                            frozen_spec=sp0,
                            local_thr=t_new,
                            local_sens=se1,
                            local_spec=sp1,
                        )
                    )

    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(out_dir, "M19C_recalibration_splits.csv"), index=False)
    q = lambda x: f"{np.median(x):.3f} ({np.percentile(x, 2.5):.3f} to {np.percentile(x, 97.5):.3f})"
    cols = [
        "frozen_citl", "recal_citl", "frozen_slope", "recal_slope",
        "frozen_brier", "recal_brier", "prevalence_brier",
        "frozen_sens", "local_sens", "frozen_spec", "local_spec", "local_thr",
    ]
    summ = r.groupby(["center", "sign", "n_cal"]).agg(**{k: (k, q) for k in cols}, n_splits=("split", "size")).reset_index()
    summ.to_csv(os.path.join(out_dir, "M19_recalibration.csv"), index=False)
    print(f"Saved M19 recalibration tables to {out_dir}")


if __name__ == "__main__":
    main()
