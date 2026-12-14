"""Rebuild image-level multilabel table from aa_primary4 YOLO labels.
Rule (as in 00_prepare_multilabel_tables.py): a sign is positive if the image has >=1 box of that class."""
import os, sys, csv, yaml
root, out = sys.argv[1], sys.argv[2]
names = yaml.safe_load(open(os.path.join(root, "dataset.yaml")))["names"]
names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
rows = []
for split in ["train", "val", "test"]:
    for f in sorted(os.listdir(os.path.join(root, "images", split))):
        iid = os.path.splitext(f)[0]; lab = {n: 0 for n in names}; cnt = {n: 0 for n in names}
        lp = os.path.join(root, "labels", split, iid + ".txt")
        if os.path.exists(lp):
            for line in open(lp, encoding="utf-8", errors="ignore"):
                p = line.split()
                if p and 0 <= int(float(p[0])) < len(names):
                    n = names[int(float(p[0]))]; lab[n] = 1; cnt[n] += 1
        rows.append(dict(image_id=iid, split=split, **lab, **{f"{n}_box_count": cnt[n] for n in names}))
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), names)
