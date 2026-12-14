#!/usr/bin/env python3
"""SAP v2 amendment M12: non-AA (AGA) control analysis with the frozen model.
Endpoint 1: AI-positive rates on AGA images (image level, case-bootstrap CI; case level any-positive, Wilson CI).
Endpoint 2 (exploratory): AA internal test (341, same centre/device) vs AGA (250) discrimination,
  score = max(black_dots, broken_hairs); plus each single sign. Case-level bootstrap within group, seed 20261125.
No thresholds or model are changed; frozen thresholds only."""
import argparse, csv, hashlib, json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import norm

TH = {"black_dots": 0.3139805495738983, "broken_hairs": 0.14520634710788727,
      "yellow_dots": 0.09493124485015869, "vascular_sign": 0.41431817412376404}
SIGNS = list(TH)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
read = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig")))

def wilson(k, n, z=norm.ppf(0.975)):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return c - h, c + h

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aga-pred", required=True)
    ap.add_argument("--internal-pred", required=True)
    ap.add_argument("--internal-index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261125)
    a = ap.parse_args()
    if os.path.isdir(a.out) and os.listdir(a.out):
        sys.exit(f"Refusing to write into non-empty folder: {a.out}")
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    aga = read(a.aga_pred)
    case_of = {r["image_id"]: r["case_id"] for r in read(a.internal_index)}
    aa = [dict(r, image_id=r["aa_image_id"], case_id=case_of[r["aa_image_id"]]) for r in read(a.internal_pred)]
    assert len(aga) == 250 and len(aa) == 341, (len(aga), len(aa))

    def group(rows, label):
        cases = sorted({r["case_id"] for r in rows})
        idx = {c: [i for i, r in enumerate(rows) if r["case_id"] == c] for c in cases}
        S = {s: np.array([float(r[f"{s}_score"]) for r in rows]) for s in SIGNS}
        return dict(rows=rows, cases=cases, idx=idx, S=S, label=label)
    G_aga, G_aa = group(aga, 0), group(aa, 1)

    def boot_idx(G):
        pick = rng.choice(len(G["cases"]), len(G["cases"]), replace=True)
        return np.concatenate([G["idx"][G["cases"][j]] for j in pick])

    # Endpoint 1: positive rates
    out1 = []
    for name, G in [("AGA", G_aga), ("AA_internal_test", G_aa)]:
        for s in SIGNS:
            pos = G["S"][s] >= TH[s]
            bs = [pos[boot_idx(G)].mean() for _ in range(a.n_boot)]
            k_case = sum(pos[G["idx"][c]].any() for c in G["cases"]); n_case = len(G["cases"])
            lo, hi = wilson(k_case, n_case)
            out1.append(dict(group=name, sign=s, n_images=len(pos), image_positive=int(pos.sum()),
                             image_rate=pos.mean(), image_ci_low=np.percentile(bs, 2.5), image_ci_high=np.percentile(bs, 97.5),
                             n_cases=n_case, case_any_positive=int(k_case), case_rate=k_case/n_case, case_ci_low=lo, case_ci_high=hi))
    # Endpoint 2: discrimination AA(1) vs AGA(0)
    scores = {"max_black_broken": lambda G: np.maximum(G["S"]["black_dots"], G["S"]["broken_hairs"])}
    scores.update({s: (lambda G, s=s: G["S"][s]) for s in SIGNS})
    out2 = []
    for nm, f in scores.items():
        x1, x0 = f(G_aa), f(G_aga)
        y = np.r_[np.ones(len(x1)), np.zeros(len(x0))]
        auc = roc_auc_score(y, np.r_[x1, x0])
        bs = []
        for _ in range(a.n_boot):
            i1, i0 = boot_idx(G_aa), boot_idx(G_aga)
            bs.append(roc_auc_score(np.r_[np.ones(len(i1)), np.zeros(len(i0))], np.r_[x1[i1], x0[i0]]))
        out2.append(dict(score=nm, primary=int(nm == "max_black_broken"), n_AA=len(x1), n_AGA=len(x0),
                         AUROC=auc, ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5)))
    def write(p, rows):
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
            for r in rows: w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    p1, p2 = os.path.join(a.out, "M12_positive_rates.csv"), os.path.join(a.out, "M12_AA_vs_AGA_discrimination.csv")
    write(p1, out1); write(p2, out2)
    man = dict(amendment="M12", seed=a.seed, n_boot=a.n_boot, thresholds=TH,
               inputs={k: sha(getattr(a, k.replace('-', '_'))) for k in ["aga-pred", "internal-pred", "internal-index"]},
               outputs={os.path.basename(p): sha(p) for p in (p1, p2)})
    json.dump(man, open(os.path.join(a.out, "M12_manifest.json"), "w"), indent=2)
    print(json.dumps(man, indent=2))

if __name__ == "__main__":
    main()
