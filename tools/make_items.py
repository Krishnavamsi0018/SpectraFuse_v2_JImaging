"""Build the item lists consumed by spectrafuse/data/preprocess.py for the open MGF-Bench sources.

DeepFakeFace (unzipped wiki.zip, insight.zip, text2img.zip, inpainting.zip under one folder):
    python tools/make_items.py dff  --root /data/dff  --out items/dff.json
WildDeepfake test split (extracted real_test/*.tar.gz and fake_test/*.tar.gz):
    python tools/make_items.py wdf  --root /data/wdf/deepfake_in_the_wild --out items/wdf.json
DFDC Kaggle sample (folder with *.mp4 and metadata.json):
    python tools/make_items.py dfdc --root /data/dfdc/train_sample_videos --out items/dfdc.json
Generic CSV (columns: src,label,method,family,split,video_id,identity):
    python tools/make_items.py csv --csv my_list.csv --dataset X --out items/x.json

DFF split rule: 80/10/10 train/val/test by IMDB-WIKI sub-folder (00-79 / 80-89 / 90-99), applied identically to
all four archives so that a forgery and its source image never fall into different splits.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

IMG = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DFF_SUBSETS = {"wiki": ("real", "real", 0), "insight": ("INS", "FS", 1), "text2img": ("T2I", "EFS-Diff", 1),
               "inpainting": ("INP", "FE-Diff", 1)}


def _bucket(p: Path) -> int:
    for part in reversed(p.parts[:-1]):
        if part.isdigit() and len(part) <= 2:
            return int(part)
    return int(hashlib.md5(p.name.encode()).hexdigest(), 16) % 100


def dff(a):
    items, root = [], Path(a.root)
    for sub, (method, family, label) in DFF_SUBSETS.items():
        base = next((d for d in [root / sub] + list(root.glob(f"*/{sub}")) if d.is_dir()), None)
        if base is None:
            print(f"[dff] folder '{sub}' not found under {root}; skipped"); continue
        for p in sorted(base.rglob("*")):
            if p.suffix.lower() not in IMG:
                continue
            b = _bucket(p.relative_to(base))
            split = "train" if b < 80 else ("val" if b < 90 else "test")
            items.append(dict(src=str(p), label=label, dataset="DFF", method=method, family=family, split=split,
                              video_id=f"{b:02d}/{p.stem}", identity=p.stem))
    return items


def wdf(a):
    max_frames = a.max_frames
    items, root = [], Path(a.root)
    for cls in ("real_test", "fake_test"):
        seqs = defaultdict(list)
        for p in (root / cls).rglob("*"):
            if p.suffix.lower() in IMG:
                seqs[p.parent].append(p)
        for d, frames in sorted(seqs.items()):
            frames.sort(key=lambda q: (len(q.stem), q.stem))
            step = max(1, len(frames) // max_frames)
            for k, p in enumerate(frames[::step][:max_frames]):
                items.append(dict(src=str(p), label=int(cls.startswith("fake")), dataset="WDF",
                                  method="real" if cls.startswith("real") else "wild", family="in-the-wild",
                                  split="test", video_id=str(d.relative_to(root)), identity=str(d.relative_to(root)),
                                  frame_idx=k, cropped=True))
    return items


def dfdc(a):
    root = Path(a.root)
    meta = json.load(open(root / "metadata.json"))
    return [dict(src=str(root / f), label=int(v["label"].upper() == "FAKE"), dataset="DFDC",
                 method="real" if v["label"].upper() == "REAL" else "dfdc", family="FS", split="test",
                 video_id=Path(f).stem, identity=v.get("original", f) or f)
            for f, v in sorted(meta.items()) if (root / f).exists()]


def from_csv(a):
    return [{**r, "label": int(r["label"]), "dataset": a.dataset} for r in csv.DictReader(open(a.csv, encoding="utf-8"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dff", "wdf", "dfdc", "csv"])
    ap.add_argument("--root"); ap.add_argument("--csv"); ap.add_argument("--dataset", default="X")
    ap.add_argument("--max-frames", type=int, default=32, help="frames kept per WDF sequence")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = {"dff": dff, "wdf": wdf, "dfdc": dfdc, "csv": from_csv}[a.mode](a)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(items, open(a.out, "w"), indent=0)
    by = defaultdict(int)
    for it in items:
        by[(it["split"], it["method"])] += 1
    print(f"{len(items)} items -> {a.out}", dict(by))


if __name__ == "__main__":
    main()
