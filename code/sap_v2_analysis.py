#!/usr/bin/env python3
"""External validation analysis following SAP v2 (sections 6.2-6.8). Tables only.

Run after L5 (reference standard) and L7 (frozen external inference) are locked.
  python sap_v2_analysis.py --reference external_reference_standard_final.csv \
     --raw L3L4_reader_exports_raw_long.csv --mapping master_blind_id_mapping.csv \
     --pred-center2 out_L7_center2/external_predictions_locked.csv \
     --pred-ext01 out_L7_EXT01/external_predictions_locked.csv \
     [--exclude-cases EXT01_QC_excluded_cases.txt] --out analysis_out
Requires: numpy, pandas, scipy, scikit-learn.
"""
import argparse, hashlib, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score, average_precision_score, cohen_kappa_score

SIGNS = ["black_dots", "broken_hairs", "yellow_dots"]
THR = {"black_dots": 0.3139805495738983, "broken_hairs": 0.14520634710788727, "yellow_dots": 0.09493124485015869}
CENTERS = ["center2", "EXT01"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---------- metric helpers ----------
def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or (len(set(a)) == 1 and len(set(b)) == 1):
        return np.nan
    return cohen_kappa_score(a, b)


def ac1(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0:
        return np.nan
    po = np.mean(a == b)
    q = (a.mean() + b.mean()) / 2
    pe = 2 * q * (1 - q)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def pabak(a, b):
    return 2 * np.mean(np.asarray(a) == np.asarray(b)) - 1 if len(a) else np.nan


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _logistic_fit(X, y, offset, iters=50):
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ beta + offset
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu) + 1e-12
        H = X.T @ (X * W[:, None])
        g = X.T @ (y - mu)
        step = np.linalg.solve(H, g)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def calibration(y, p):
    y, lp = np.asarray(y, float), logit(p)
    if len(set(y)) < 2:
        return np.nan, np.nan
    slope = _logistic_fit(np.column_stack([np.ones_like(lp), lp]), y, np.zeros_like(lp))[1]
    intercept = _logistic_fit(np.ones((len(y), 1)), y, lp)[0]
    return intercept, slope


def perf(y, p, thr):
    y, p = np.asarray(y, int), np.asarray(p, float)
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    two = len(set(y)) == 2
    ci, cs = calibration(y, p)
    return {
        "AUROC": roc_auc_score(y, p) if two else np.nan,
        "AP": average_precision_score(y, p) if two else np.nan,
        "sensitivity": sens, "specificity": spec, "PPV": ppv, "NPV": npv,
        "balanced_accuracy": np.nanmean([sens, spec]),
        "F1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan,
        "Brier": float(np.mean((p - y) ** 2)),
        "calibration_intercept": ci, "calibration_slope": cs,
    }


def boot_ci(fn, n, n_boot, rng):
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            vals.append(fn(idx))
        except Exception:
            vals.append(np.nan)
    vals = np.array(vals, dtype=float)
    if vals.ndim == 1:
        vals = vals[:, None]
    return np.nanpercentile(vals, 2.5, axis=0), np.nanpercentile(vals, 97.5, axis=0)


def main():
    ap = argparse.ArgumentParser()
    for k in ["reference", "raw", "mapping", "pred-center2", "pred-ext01", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--exclude-cases", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261123)
    a = ap.parse_args()
    if os.path.isdir(a.out) and os.listdir(a.out):
        sys.exit(f"Refusing to write into non-empty folder: {a.out}")
    os.makedirs(a.out, exist_ok=True)
    O = lambda name: os.path.join(a.out, name)

    ref = pd.read_csv(a.reference, dtype=str, encoding="utf-8-sig")
    raw = pd.read_csv(a.raw, dtype=str, encoding="utf-8-sig")
    mp = pd.read_csv(a.mapping, dtype=str, encoding="utf-8-sig")
    preds = pd.concat([pd.read_csv(getattr(a, "pred_center2"), dtype=str), pd.read_csv(getattr(a, "pred_ext01"), dtype=str)])
    excl = set()
    if a.exclude_cases:
        excl = {l.strip() for l in open(a.exclude_cases, encoding="utf-8") if l.strip()}
    ref = ref[~ref.case_id.isin(excl)].copy()

    df = ref.merge(preds[["image_id"] + [f"{s}_score" for s in SIGNS]], on="image_id", how="left")
    if df[[f"{s}_score" for s in SIGNS]].isna().any().any():
        sys.exit("Some reference images have no model prediction")
    for s in SIGNS:
        df[f"{s}_score"] = df[f"{s}_score"].astype(float)
        df[f"{s}_ai"] = (df[f"{s}_score"] >= THR[s]).astype(int)

    exp = raw[raw.reader.isin(["R1", "R2"])]
    for rd in ["R1", "R2"]:
        x = exp[exp.reader == rd].set_index("blind_id")
        for s in SIGNS + ["quality"]:
            df[f"{rd}_{s}"] = df.blind_id.map(x[s])

    rng = np.random.default_rng(a.seed)
    flow, t_perf, t_agree, t_stud, t_hard, t_sens, t_ref = [], [], [], [], [], [], []

    for c in CENTERS:
        dc_all = df[df.center == c]
        flow.append({"center": c, "index_images": len(dc_all),
                     "excluded_cases_QC": int(ref.case_id.isin(excl).sum()) if c == "EXT01" else 0,
                     "final_unreadable": int((dc_all.quality_final == "3").sum())})
        for s in SIGNS:
            d = dc_all[dc_all[s].isin(["0", "1"])].reset_index(drop=True)
            y, p = d[s].astype(int).values, d[f"{s}_score"].values
            flow.append({"center": c, "sign": s, "analysed": len(d), "positives": int(y.sum()),
                         "unresolved_excluded": int((dc_all[s] == "9").sum() - (dc_all.quality_final == "3").sum())})
            # 6.2 performance
            est = perf(y, p, THR[s])
            keys = list(est)
            lo, hi = boot_ci(lambda i: [perf(y[i], p[i], THR[s])[k] for k in keys], len(y), a.n_boot, rng)
            for j, k in enumerate(keys):
                t_perf.append({"center": c, "sign": s, "metric": k, "estimate": est[k], "ci_low": lo[j], "ci_high": hi[j], "n": len(y)})

            # 6.3 AI vs experts (raw pre-adjudication reads), images not finally unreadable
            e = dc_all[(dc_all.quality_final != "3") & dc_all[f"R1_{s}"].isin(["0", "1"]) & dc_all[f"R2_{s}"].isin(["0", "1"])].reset_index(drop=True)
            r1, r2, ai = e[f"R1_{s}"].astype(int).values, e[f"R2_{s}"].astype(int).values, e[f"{s}_ai"].values

            def agree(i):
                k12, k1, k2 = kappa(r1[i], r2[i]), kappa(ai[i], r1[i]), kappa(ai[i], r2[i])
                return [k12, k1, k2, (k1 + k2) / 2, (k1 + k2) / 2 - k12,
                        ac1(r1[i], r2[i]), (ac1(ai[i], r1[i]) + ac1(ai[i], r2[i])) / 2,
                        pabak(r1[i], r2[i]), (pabak(ai[i], r1[i]) + pabak(ai[i], r2[i])) / 2,
                        np.mean(r1[i] == r2[i]), (np.mean(ai[i] == r1[i]) + np.mean(ai[i] == r2[i])) / 2]
            names = ["kappa_R1_R2", "kappa_AI_R1", "kappa_AI_R2", "kappa_AI_experts", "delta_kappa",
                     "AC1_R1_R2", "AC1_AI_experts", "PABAK_R1_R2", "PABAK_AI_experts", "PO_R1_R2", "PO_AI_experts"]
            est_a = agree(np.arange(len(e)))
            lo, hi = boot_ci(agree, len(e), a.n_boot, rng)
            for j, k in enumerate(names):
                row = {"center": c, "sign": s, "measure": k, "estimate": est_a[j], "ci_low": lo[j], "ci_high": hi[j], "n": len(e),
                       "excluded_pairs_with_9": int(((dc_all.quality_final != "3") & ~(dc_all[f"R1_{s}"].isin(["0", "1"]) & dc_all[f"R2_{s}"].isin(["0", "1"]))).sum())}
                if k == "delta_kappa":
                    row["verdict"] = ("higher than experts" if lo[j] > 0 else "comparable to experts" if lo[j] > -0.10 else "lower than experts")
                t_agree.append(row)

            # 6.4 AI vs students vs experts, against final reference
            st = raw[raw.reader.str.startswith("S") & raw.blind_id.isin(d.blind_id)][["reader", "blind_id", s]].copy()
            st = st.merge(d[["blind_id", s]].rename(columns={s: "ref"}), on="blind_id")
            st_valid = st[st[s].isin(["0", "1"])]
            case_index = {b: i for i, b in enumerate(d.blind_id)}
            st_valid = st_valid.assign(ci=st_valid.blind_id.map(case_index), y=st_valid.ref.astype(int), r=st_valid[s].astype(int))
            sy, sr, sci = st_valid.y.values, st_valid.r.values, st_valid.ci.values
            aip = d[f"{s}_ai"].values

            def ss(yv, rv):
                return (np.mean(rv[yv == 1] == 1) if (yv == 1).any() else np.nan, np.mean(rv[yv == 0] == 0) if (yv == 0).any() else np.nan)

            def comp(i):
                cnt = np.bincount(i, minlength=len(y))
                w = cnt[sci]
                sens_s = np.sum(w * ((sy == 1) & (sr == 1))) / max(np.sum(w * (sy == 1)), 1)
                spec_s = np.sum(w * ((sy == 0) & (sr == 0))) / max(np.sum(w * (sy == 0)), 1)
                sa, pa = ss(y[i], aip[i])
                return [sa, pa, sens_s, spec_s, sa - sens_s, pa - spec_s]
            cn = ["AI_sensitivity", "AI_specificity", "students_sensitivity", "students_specificity", "diff_sensitivity_AI_minus_students", "diff_specificity_AI_minus_students"]
            est_c = comp(np.arange(len(y)))
            lo, hi = boot_ci(comp, len(y), a.n_boot, rng)
            miss = float(np.mean(~st[s].isin(["0", "1"]))) if len(st) else np.nan
            for j, k in enumerate(cn):
                t_stud.append({"center": c, "sign": s, "measure": k, "estimate": est_c[j], "ci_low": lo[j], "ci_high": hi[j],
                               "student_reads": len(st_valid), "student_unable_share": miss})
            for rd, g in st_valid.groupby("reader"):
                se, sp = ss(g.y.values, g.r.values)
                t_stud.append({"center": c, "sign": s, "measure": f"operating_point_{rd}", "estimate": np.nan, "sensitivity": se, "specificity": sp, "student_reads": len(g)})
            for rd in ["R1", "R2"]:
                v = d[d[f"{rd}_{s}"].isin(["0", "1"])]
                se, sp = ss(v[s].astype(int).values, v[f"{rd}_{s}"].astype(int).values)
                t_stud.append({"center": c, "sign": s, "measure": f"descriptive_{rd}_vs_consensus(biased)", "estimate": np.nan, "sensitivity": se, "specificity": sp, "student_reads": len(v)})

            # 6.6 hard cases
            dist = np.abs(d[f"{s}_score"].values - THR[s])
            hard = d[f"{s}_hard"].astype(int).values == 1
            if hard.any() and (~hard).any():
                u = mannwhitneyu(dist[hard], dist[~hard], alternative="two-sided")
                t_hard.append({"center": c, "sign": s, "n_hard": int(hard.sum()), "n_easy": int((~hard).sum()),
                               "median_dist_hard": float(np.median(dist[hard])), "median_dist_easy": float(np.median(dist[~hard])), "p_value": u.pvalue})

            # 6.7 sensitivity analyses (AUROC / AP)
            base = dc_all[dc_all.quality_final != "3"]
            for label, sub in [("unresolved_as_positive", base.assign(**{s: base[s].replace("9", "1")})),
                               ("unresolved_as_negative", base.assign(**{s: base[s].replace("9", "0")})),
                               ("exclude_quality_moderate", dc_all[(dc_all.quality_final == "1") & dc_all[s].isin(["0", "1"])])]:
                yy, pp = sub[s].astype(int).values, sub[f"{s}_score"].values
                t_sens.append({"center": c, "sign": s, "analysis": label, "n": len(yy),
                               "AUROC": roc_auc_score(yy, pp) if len(set(yy)) == 2 else np.nan,
                               "AP": average_precision_score(yy, pp) if len(set(yy)) == 2 else np.nan})

            # M11 reference-standard sensitivity: each expert alone as reference
            for rd in ["R1", "R2"]:
                e2 = dc_all[(dc_all.quality_final != "3") & dc_all[f"{rd}_{s}"].isin(["0", "1"])].reset_index(drop=True)
                yy, pp = e2[f"{rd}_{s}"].astype(int).values, e2[f"{s}_score"].values
                f2 = lambda i: [roc_auc_score(yy[i], pp[i]), average_precision_score(yy[i], pp[i])]
                est2 = f2(np.arange(len(yy)))
                lo2, hi2 = boot_ci(f2, len(yy), a.n_boot, rng)
                t_ref.append({"center": c, "sign": s, "reference": f"{rd}_alone", "n": len(yy), "positives": int(yy.sum()),
                              "AUROC": est2[0], "AUROC_ci_low": lo2[0], "AUROC_ci_high": hi2[0],
                              "AP": est2[1], "AP_ci_low": lo2[1], "AP_ci_high": hi2[1]})

    # 6.5 intra-reader and student-pair agreement (independent of model)
    t_intra = []
    rep = mp[mp.is_repeat == "1"][["blind_id", "repeat_of"]]
    for rd in ["R1", "R2"]:
        x = raw[raw.reader == rd].set_index("blind_id")
        for s in SIGNS:
            a1, a2 = x.loc[rep.repeat_of, s].values, x.loc[rep.blind_id, s].values
            k = (a1 != "9") & (a2 != "9")
            a1, a2 = a1[k].astype(int), a2[k].astype(int)
            t_intra.append({"comparison": f"{rd}_repeat", "sign": s, "n": len(a1), "kappa": kappa(a1, a2), "AC1": ac1(a1, a2), "PO": np.mean(a1 == a2)})
    stu = raw[raw.reader.str.startswith("S")]
    for s in SIGNS:
        pr = stu.sort_values("reader").groupby("blind_id")[s].agg(list)
        pr = pr[pr.str.len() == 2]
        a1 = np.array([v[0] for v in pr]); a2 = np.array([v[1] for v in pr])
        k = (a1 != "9") & (a2 != "9")
        a1, a2 = a1[k].astype(int), a2[k].astype(int)
        t_intra.append({"comparison": "student_pairs", "sign": s, "n": len(a1), "kappa": kappa(a1, a2), "AC1": ac1(a1, a2), "PO": np.mean(a1 == a2)})

    for name, t in [("T0_flow.csv", flow), ("T2_performance.csv", t_perf), ("T3_AI_vs_expert_agreement.csv", t_agree),
                    ("T4_AI_vs_students.csv", t_stud), ("T5_reader_consistency.csv", t_intra),
                    ("S1_hard_cases.csv", t_hard), ("S2_sensitivity.csv", t_sens), ("S3_reference_each_expert.csv", t_ref)]:
        pd.DataFrame(t).to_csv(O(name), index=False, encoding="utf-8-sig")
    manifest = {"inputs_sha256": {k: sha(getattr(a, k.replace("-", "_"))) for k in ["reference", "raw", "mapping", "pred-center2", "pred-ext01"]},
                "excluded_cases": sorted(excl), "n_boot": a.n_boot, "seed": a.seed, "thresholds": THR,
                "outputs_sha256": {f: sha(O(f)) for f in sorted(os.listdir(a.out)) if f.endswith(".csv")}}
    json.dump(manifest, open(O("analysis_manifest.json"), "w"), indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
