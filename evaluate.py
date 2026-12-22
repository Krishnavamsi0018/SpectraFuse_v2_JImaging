"""Evaluate a trained checkpoint on every MGF-Bench test set (+ robustness suite).

    python evaluate.py --ckpt runs/p1/spectrafuse_s0/best.pt --bench configs/mgf_bench.yaml \
        --out results/p1/spectrafuse_s0.json --robustness ffpp cdf

Writes metrics (frame + video level), bootstrap CIs, ROC points, raw scores (.npz, for DeLong tests),
mean AFBG band gates / CDAF gate, and a 2,000-sample embedding subset for t-SNE.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from spectrafuse.data.augment import DEGRADATION_LEVELS
from spectrafuse.data.datasets import EvalDataset, read_manifest
from spectrafuse.metrics import binary_metrics, bootstrap_auc_ci, roc_points, video_level
from spectrafuse.models import load_checkpoint
from spectrafuse.utils import load_yaml


@torch.no_grad()
def run(model, rows, size, device, degradation=None, bs=64, workers=4, collect=False):
    model.eval()
    dl = DataLoader(EvalDataset(rows, size, degradation), batch_size=bs, num_workers=workers)
    probs = np.zeros(len(rows), np.float32)
    emb, gates, fgate, labs = [], [], [], []
    for x, y, idx in dl:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(x.to(device))
        probs[idx.numpy()] = torch.sigmoid(out["logit"].float()).cpu().numpy()
        if collect:
            labs.append(y.numpy())
            if "embed" in out:
                emb.append(out["embed"].float().cpu().numpy())
            st = model.interpretability_state() if hasattr(model, "interpretability_state") else {}
            if st.get("band_gates") is not None:
                gates.append(st["band_gates"].cpu().numpy())
            if st.get("fusion_gate") is not None:
                fgate.append(st["fusion_gate"].cpu().numpy())
    extra = {}
    if collect:
        extra["embed"] = np.concatenate(emb) if emb else None
        lab = np.concatenate(labs) if labs else np.zeros(0)
        G = np.concatenate(gates) if gates else None
        FG = np.concatenate(fgate) if fgate else None
        extra["band_gates"] = None if G is None else {
            k: G[lab == v].mean(0).tolist() for k, v in (("real", 0), ("fake", 1)) if (lab == v).any()}
        extra["fusion_gate"] = None if FG is None else {
            k: float(FG[lab == v].mean()) for k, v in (("real", 0), ("fake", 1)) if (lab == v).any()}
    return probs, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bench", required=True, help="YAML: {test_sets: {name: manifest_path}}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--robustness", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint(a.ckpt, device)
    bench = load_yaml(a.bench)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res = {"model": cfg["model"], "ckpt": a.ckpt, "frame": {}, "video": {}, "ci": {}, "roc": {}, "robustness": {}}
    scores = {}
    rng = np.random.default_rng(0)
    for name, man in bench["test_sets"].items():
        rows = read_manifest(man, "test")
        y = np.array([r["label"] for r in rows])
        p, extra = run(model, rows, cfg["img_size"], device, workers=a.workers, collect=True)
        scores[name] = p
        res["frame"][name] = binary_metrics(y, p)
        res["ci"][name] = bootstrap_auc_ci(y, p)
        res["roc"][name] = roc_points(y, p)
        vy, vp = video_level(y, p, [r["dataset"] + "/" + r["video_id"] for r in rows])
        res["video"][name] = binary_metrics(vy, vp)
        if extra.get("band_gates") is not None:
            res.setdefault("band_gates", {})[name] = extra["band_gates"]
            res.setdefault("fusion_gate", {})[name] = extra["fusion_gate"]
        if extra.get("embed") is not None:
            sel = rng.choice(len(rows), size=min(2000, len(rows)), replace=False)
            np.savez_compressed(Path(a.out).with_suffix(f".{name}.embed.npz"), embed=extra["embed"][sel],
                                label=y[sel], method=np.array([rows[i]["method"] for i in sel]))
        if name in a.robustness:
            res["robustness"][name] = {}
            for kind, levels in DEGRADATION_LEVELS.items():
                aucs = []
                for lv in levels:
                    pd, _ = run(model, rows, cfg["img_size"], device, degradation=(kind, lv), workers=a.workers)
                    aucs.append(binary_metrics(y, pd).get("auc"))
                res["robustness"][name][kind] = {"levels": levels, "auc": aucs}
    json.dump(res, open(a.out, "w"), indent=1)
    np.savez_compressed(Path(a.out).with_suffix(".scores.npz"), **scores)
    print(json.dumps({k: round(v.get("auc", float("nan")), 4) for k, v in res["frame"].items()}))


if __name__ == "__main__":
    main()
