"""Export an MGF-Bench manifest to a DeepfakeBench-style dataset JSON so that F3-Net, SPSL, SRM, RECCE, UCF,
SBI and Capsule-Forensics can be trained/evaluated with their official DeepfakeBench code on identical crops.

Layout written:  {dataset: {label_name: {split: {"c23": {video_id: {"label": label_name, "frames": [...]}}}}}}
This mirrors DeepfakeBench's dataset_json files; check the field names against the DeepfakeBench version you
use (the layout has changed slightly between releases) and adapt `label_name` to its label dictionary.

    python tools/export_deepfakebench_json.py --manifest /data/mgf/ffpp_c23_train.csv --name FaceForensics++ \
        --out dfb_json/FaceForensics++.json
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--comp", default="c23")
a = ap.parse_args()
root = Path(a.manifest).parent
tree = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict))))
for r in csv.DictReader(open(a.manifest, encoding="utf-8")):
    lab = f"{a.name}-real" if r["label"] == "0" else f"{a.name}-{r['method']}"
    v = tree[lab][r["split"]][a.comp].setdefault(r["video_id"], {"label": lab, "frames": []})
    v["frames"].append(str((root / r["path"]).resolve()))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump({a.name: tree}, open(a.out, "w"), indent=1)
print("wrote", a.out)
