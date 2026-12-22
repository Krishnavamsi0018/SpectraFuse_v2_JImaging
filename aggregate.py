"""Merge per-run evaluation files into the single results.json consumed by paper_build/build_paper.py
(open-data protocol: DFF in-domain; unseen targets T2I, INP, WDF; leave-one-generator-out P2).

Expected layout (written by evaluate.py / attack_eval.py / train.py):
    results/p1/<method>_s<seed>.json (+ .scores.npz, .<set>.embed.npz) ; results/p1/labels_<set>.npy
    results/p1/adv_<method>_s0.json
    results/logo/<method>_<G>_s0.json          G in INS, T2I, INP (test set name "HELD")
    results/ablation/<A0..A6, L1..L6>_s0.json
    runs/p1/spectrafuse_s0/train_log.jsonl

    python aggregate.py --results results --runs runs --out ../paper_build/results_measured.json --gpu "NVIDIA T4"
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from spectrafuse.metrics import delong_test

P1_TARGETS = ["T2I", "INP", "WDF"]
VIDEO_SETS = ["WDF"]
OURS = "spectrafuse"
METHODS = ["mesoinception4", "resnet50", "xception", "efficientnet_b4", "sbi", "vit_b16", "swin_t", "univfd", OURS]
ABLATIONS = {
    "A0": "Spatial stream only (EfficientNet-B4)", "A1": "A0 + SBI pseudo-fakes", "A2": "A1 + SAS pseudo-fakes",
    "A3": "A2 + spectral stream, concat fusion", "A4": "A3 with CDAF instead of concat", "A5": "A4 + radial-spectrum token",
    "A6": "A5 + FA-SupCon + auxiliary loss (full)", "L1": "Full w/o DCT/AFBG branch", "L2": "Full w/o SRM branch",
    "L3": "Full with fixed (non-learnable) band masks", "L4": "Full w/o SAS", "L5": "Full w/o SBI",
    "L6": "Full with additive fusion"}


def runs_of(folder: Path, method: str) -> list[dict]:
    return [json.load(open(p)) for p in sorted(glob.glob(str(folder / f"{method}_s*.json")))]


def mean_std(vals):
    v = [x for x in vals if x is not None]
    return [float(np.mean(v)), float(np.std(v))] if v else [None, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--runs", default="runs")
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="[GPU model]", help="hardware string printed in Section 6.1")
    a = ap.parse_args()
    R = Path(a.results)
    out = {"provenance": "measured", "setup": {"gpu": a.gpu}, "p1_targets": P1_TARGETS, "indomain": {},
           "p1_auc": {}, "p1_video_auc": {}, "p1_cls": {}, "delong_p": {}, "logo": {}, "robustness": {},
           "adversarial": {}, "ablation": [], "roc": defaultdict(dict)}
    for m in a.methods:
        rs = runs_of(R / "p1", m)
        if not rs:
            print("missing P1 results for", m); continue
        fr = [r["frame"] for r in rs]
        out["indomain"][m] = {k: mean_std([f["DFF"][k] for f in fr])[0] for k in ["acc", "precision", "recall", "f1", "auc"]}
        out["p1_auc"][m] = {d: mean_std([f[d].get("auc") for f in fr]) for d in P1_TARGETS}
        out["p1_video_auc"][m] = {d: mean_std([r["video"][d].get("auc") for r in rs])[0] for d in VIDEO_SETS}
        out["p1_cls"][m] = {k: float(np.mean([f[d][k] for f in fr for d in P1_TARGETS])) for k in
                            ["acc", "precision", "recall", "f1"]}
        out.setdefault("p1_ci", {})[m] = {d: rs[0]["ci"][d] for d in ["DFF"] + P1_TARGETS if d in rs[0].get("ci", {})}
        out.setdefault("p1_cls_t", {})[m] = {d: {k: float(np.mean([f[d][k] for f in fr])) for k in
                                                 ["precision", "recall", "f1", "ap", "eer"]} for d in P1_TARGETS}
        out.setdefault("n_seeds", {})[m] = len(rs)
        for d in P1_TARGETS:
            out["roc"][d][m] = rs[0]["roc"][d]
        if "DFF" in rs[0].get("robustness", {}):
            for kind, v in rs[0]["robustness"]["DFF"].items():
                out["robustness"].setdefault(kind, {"levels": v["levels"]})[m] = v["auc"]
        if m == OURS and "band_gates" in rs[0]:
            bg, fg = rs[0]["band_gates"], rs[0].get("fusion_gate", {})
            spec = [("Real (DFF)", "DFF", "real"), ("Face swap (InsightFace)", "DFF", "fake"),
                    ("Diffusion inpainting", "INP", "fake"), ("Diffusion T2I", "T2I", "fake")]
            out["band_gates"] = {n: bg[d][c] for n, d, c in spec if d in bg and c in bg[d]}
            out["fusion_gate"] = {n: fg[d][c] for n, d, c in spec if d in fg and c in fg[d]}
        adv = R / "p1" / f"adv_{m}_s0.json"
        if adv.exists():
            out["adversarial"][m] = {k: json.load(open(adv))[k]["auc"] for k in ["clean", "fgsm", "pgd10"]}
        lg = {}
        for g in ("INS", "T2I", "INP"):
            f = R / "logo" / f"{m}_{g}_s0.json"
            if f.exists():
                lg[g] = json.load(open(f))["frame"]["HELD"]["auc"]
        if len(lg) == 3:
            out["logo"][m] = lg
    # DeLong tests: ours vs. each baseline (seed-0 scores)
    so_p = R / "p1" / f"{OURS}_s0.scores.npz"
    if so_p.exists():
        so = np.load(so_p)
        labels = {d: np.load(R / "p1" / f"labels_{d}.npy") for d in P1_TARGETS if (R / "p1" / f"labels_{d}.npy").exists()}
        for m in a.methods:
            sm = R / "p1" / f"{m}_s0.scores.npz"
            if m != OURS and sm.exists():
                sb = np.load(sm)
                out["delong_p"][m] = {d: delong_test(labels[d], so[d], sb[d])["p"] for d in labels}
    for aid, name in ABLATIONS.items():
        f = R / "ablation" / f"{aid}_s0.json"
        if f.exists():
            fr = json.load(open(f))["frame"]
            out["ablation"].append({"id": aid, "name": name, **{d: fr[d]["auc"] for d in fr},
                                    "avg": float(np.mean([fr[d]["auc"] for d in P1_TARGETS]))})
    log = Path(a.runs) / "p1" / f"{OURS}_s0" / "train_log.jsonl"
    if log.exists():
        L = [json.loads(l) for l in open(log)]
        out["curves"] = {"epoch": [l["epoch"] for l in L], "train_loss": [l["train_total"] for l in L],
                         "val_auc": [l["val_auc"] for l in L], "monitor_auc": [l.get("monitor_auc") for l in L]}
    emb = sorted(glob.glob(str(R / "p1" / f"{OURS}_s0.*.embed.npz")))
    if emb:
        from sklearn.manifold import TSNE
        E, G = [], []
        for f in emb:
            z = np.load(f, allow_pickle=True); name = Path(f).name.split(".")[1]
            sel = np.arange(min(400, len(z["label"])))
            E.append(z["embed"][sel]); G += ["Real" if l == 0 else f"Fake: {name}" for l in z["label"][sel]]
        xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(np.concatenate(E))
        out["tsne"] = {"x": xy[:, 0].tolist(), "y": xy[:, 1].tolist(), "group": G}
        # embedding statistics on all test embeddings: cosine distance of each group to the real-face centroid and
        # the share of each group's 10 nearest neighbours that are real faces (cosine, sample of up to 1500 per group)
        rng = np.random.default_rng(0); Z, H = [], []
        for f in emb:
            z = np.load(f, allow_pickle=True); name = Path(f).name.split(".")[1]
            for lab, grp in ((0, "Real"), (1, f"Fake: {name}")):
                idx = np.flatnonzero(z["label"] == lab)
                if grp == "Real" and any(h == "Real" for h in H):
                    continue
                idx = rng.choice(idx, min(1500, len(idx)), replace=False)
                Z.append(z["embed"][idx]); H += [grp] * len(idx)
        Z = np.concatenate(Z).astype(np.float32); Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8; H = np.array(H)
        cr = Z[H == "Real"].mean(0); cr /= np.linalg.norm(cr)
        S = Z @ Z.T; np.fill_diagonal(S, -np.inf); nn = np.argsort(-S, axis=1)[:, :10]
        out["embed_stats"] = {g: {"dist_real_centroid": float(np.mean(1 - Z[H == g] @ cr)),
                                  "knn_real_share": float(np.mean(H[nn[H == g]] == "Real")), "n": int((H == g).sum())}
                              for g in sorted(set(H))}
    out["roc"] = dict(out["roc"])
    out["methods"] = [m for m in a.methods if m in out["indomain"]]
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
