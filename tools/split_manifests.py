"""Derive the per-protocol manifests from the preprocessed DFF / WDF / DFDC manifests.

    python tools/split_manifests.py --dff /data/mgf/dff.csv --wdf /data/mgf/wdf.csv --dfdc /data/mgf/dfdc.csv --out /data/mgf

Writes:
  p1_train.csv          DFF real + InsightFace (train/val splits)          -> protocol P1 training
  test_DFF.csv          DFF real + InsightFace (test split)                -> in-domain test
  test_T2I.csv          DFF real + text-to-image (test split)              -> unseen target
  test_INP.csv          DFF real + inpainting (test split)                 -> unseen target
  test_WDF.csv, test_DFDC.csv                                              -> unseen targets
  logo_train_wo<G>.csv / logo_test_<G>.csv for G in INS, T2I, INP          -> protocol P2
Paths are written relative to the output folder.
"""
import argparse
import csv
import os
from pathlib import Path

FIELDS = ["path", "label", "dataset", "method", "family", "split", "video_id", "identity", "frame_idx", "landmarks"]


def load(p):
    root = Path(p).parent
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    for r in rows:
        if not Path(r["path"]).is_absolute():
            r["path"] = str((root / r["path"]).resolve())
    return rows


def write(rows, p):
    """Paths are stored relative to the manifest's folder, so the folder can be moved (e.g. Kaggle input mounts)."""
    base = Path(p).parent.resolve()
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
        for r in rows:
            r = dict(r)
            r["path"] = os.path.relpath(r["path"], base).replace("\\", "/")
            if r.get("landmarks"):
                r["landmarks"] = os.path.relpath(r["landmarks"], base).replace("\\", "/")
            w.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"{len(rows):7d} rows -> {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dff", required=True); ap.add_argument("--wdf"); ap.add_argument("--dfdc")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    D = load(a.dff)
    pick = lambda methods, splits: [r for r in D if r["method"] in methods and r["split"] in splits]
    write(pick({"real", "INS"}, {"train", "val"}), out / "p1_train.csv")
    write(pick({"real", "INS"}, {"test"}), out / "test_DFF.csv")
    write(pick({"real", "T2I"}, {"test"}), out / "test_T2I.csv")
    write(pick({"real", "INP"}, {"test"}), out / "test_INP.csv")
    for g in ("INS", "T2I", "INP"):
        others = {"real", "INS", "T2I", "INP"} - {g}
        write(pick(others, {"train", "val"}), out / f"logo_train_wo{g}.csv")
        write(pick({"real", g}, {"test"}), out / f"logo_test_{g}.csv")
    for name, p in (("WDF", a.wdf), ("DFDC", a.dfdc)):
        if p:
            write(load(p), out / f"test_{name}.csv")


if __name__ == "__main__":
    main()
