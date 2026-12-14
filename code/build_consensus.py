#!/usr/bin/env python3
"""L5: build the final external reference standard (SAP v2, section 3).

Inputs (all local, PI-only):
  --mapping     master_blind_id_mapping.csv
  --raw         L3L4_reader_exports_raw_long.csv  (locked R1/R2 + student export)
  --adj         ADJ_results_*.csv                 (adjudicator export from the local page)
  --out         output folder (must be empty or new)
Rules:
  sign  : R1 == R2 and neither is 9 -> that value; otherwise majority of non-9 votes
          among R1, R2, ADJ (>= 2 identical votes); otherwise 9 (unresolved).
  quality: if either expert = 3, final = ADJ quality; otherwise the worse of R1 and R2.
          Final quality 3 -> all three signs set to 9 (excluded).
Only the 830 original index images are used; hidden repeats are ignored here.
"""
import argparse, csv, hashlib, json, os, sys
from collections import Counter

SIGNS = ["black_dots", "broken_hairs", "yellow_dots"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--adj", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.isdir(a.out) and os.listdir(a.out):
        sys.exit(f"Refusing to write into non-empty folder: {a.out}")
    os.makedirs(a.out, exist_ok=True)

    mp = {r["blind_id"]: r for r in read(a.mapping) if r["is_repeat"] == "0"}
    raw = read(a.raw)
    exp = {(r["reader"], r["blind_id"]): r for r in raw if r["reader"] in ("R1", "R2")}
    adj = {r["blind_id"]: r for r in read(a.adj)}

    rows, problems, tally = [], [], Counter()
    for b, m in sorted(mp.items()):
        r1, r2 = exp.get(("R1", b)), exp.get(("R2", b))
        if r1 is None or r2 is None:
            problems.append(f"{b}: missing expert read")
            continue
        q1, q2 = r1["quality"], r2["quality"]
        need_q = "3" in (q1, q2)
        need = {s: (r1[s] != r2[s]) or "9" in (r1[s], r2[s]) for s in SIGNS}
        a_row = adj.get(b)
        if (need_q or any(need.values())) and a_row is None:
            problems.append(f"{b}: needs adjudication but ADJ has no record")
            continue
        out = {"blind_id": b, "center": m["center"], "case_id": m["case_id"], "image_id": m["image_id"]}
        if need_q:
            out["quality_final"] = a_row["quality"]
            out["quality_source"] = "ADJ"
        else:
            out["quality_final"] = max(q1, q2)
            out["quality_source"] = "experts_worse"
        for s in SIGNS:
            if not need[s]:
                v, src = r1[s], "R1=R2"
            else:
                votes = [x for x in (r1[s], r2[s], a_row[s]) if x != "9"]
                c = Counter(votes).most_common(1)
                v, src = (c[0][0], "majority") if c and c[0][1] >= 2 else ("9", "unresolved")
            if out["quality_final"] == "3":
                v, src = "9", "unreadable_image"
            out[s] = v
            out[f"{s}_source"] = src
            out[f"{s}_hard"] = int(r1[s] != r2[s] or "9" in (r1[s], r2[s]))
            tally[(s, src)] += 1
        rows.append(out)

    if problems:
        with open(os.path.join(a.out, "PROBLEMS.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(problems))
        sys.exit(f"{len(problems)} problems; nothing locked. See PROBLEMS.txt")

    fields = list(rows[0])
    p_out = os.path.join(a.out, "external_reference_standard_final.csv")
    with open(p_out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summary = {
        "n_images": len(rows),
        "by_center": Counter(r["center"] for r in rows),
        "final_unreadable": sum(r["quality_final"] == "3" for r in rows),
        "label_sources": {f"{s}|{src}": n for (s, src), n in sorted(tally.items())},
        "positives": {s: {c: sum(r[s] == "1" for r in rows if r["center"] == c) for c in ("center2", "EXT01")} for s in SIGNS},
        "inputs_sha256": {"mapping": sha(a.mapping), "raw": sha(a.raw), "adj": sha(a.adj)},
        "output_sha256": sha(p_out),
    }
    json.dump(summary, open(os.path.join(a.out, "L5_consensus_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
