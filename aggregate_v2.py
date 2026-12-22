"""Add the SpectraFuse-v2 results to the measured results file (run after aggregate.py).

SpectraFuse-v2 = probability average of two fusion heads (ml_ssl: attention over 12 CLIP layer tokens; clip_lin_ssl:
linear head on the final CLIP embedding), both trained with SBI + SAS + reconstruction (LDR) pseudo-fakes.
Runs (each = one draw of the cached training stream x one head seed):
    results/v2_final/sfv2_s{0,1,2}.json   cache seed 0, head seeds 0-2 (Kaggle session A; includes video metrics)
    results/v2/                           pilot: cache seed 0, head seed 0 (used only if v2_final is absent)
    results/v2_confirm/                   cache seed 1, head seeds 0-2
Pixel-level evaluation, robustness, attacks, diagnostic: results/p1/sfv2_s0.json, adv_sfv2_s0.json, diag_sfv2.json
P2: results/v2_logo/<G>/<tag>_s<seed>.json (detector = sfv2) and results/logo/<baseline>_<G>_s0.json

    python aggregate_v2.py --results kaggle_out/results --inout ../paper_build/results_measured.json
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np

from spectrafuse.metrics import binary_metrics, bootstrap_auc_ci, delong_test, roc_points

OURS2 = "sfv2"
MEMBERS = ("ml_ssl", "clip_lin_ssl")
SETS = ["DFF", "T2I", "INP", "WDF"]
TG = ["T2I", "INP", "WDF"]
# ablation rows of the v2 study: tag -> description (all on frozen CLIP ViT-L/14 features)
V2_ABL = [
    ("clip_lin", "B0", "Linear head on final embedding (UnivFD-style probe)", "dataset fakes"),
    ("ml", "B1", "Attention head over 12 layer tokens", "dataset fakes"),
    ("mlf", "B2", "B1 + final-embedding token", "dataset fakes"),
    ("ml_ss", "B3", "B1 trained with SBI + SAS", "+ SBI, SAS"),
    ("clip_lin_ssl", "B4", "B0 trained with SBI + SAS + LDR", "+ SBI, SAS, LDR"),
    ("ml_ssl", "B5", "B1 trained with SBI + SAS + LDR", "+ SBI, SAS, LDR"),
    ("mlf_ssl", "B6", "B2 trained with SBI + SAS + LDR", "+ SBI, SAS, LDR"),
    ("v2_noldr", "E1", "B3 + SpectraFuse-v1 expert token", "+ SBI, SAS"),
    ("v2", "E2", "B5 + SpectraFuse-v1 expert token", "+ SBI, SAS, LDR"),
    ("v2_nodrop", "E3", "E2 without stream dropout", "+ SBI, SAS, LDR"),
    ("v2_nocon", "E4", "E2 without the contrastive term", "+ SBI, SAS, LDR"),
    ("sfv2", "SF", "SpectraFuse-v2: mean probability of B4 and B5", "+ SBI, SAS, LDR"),
]


def tagged(folder: Path, tag: str) -> list[str]:
    """Result files of exactly this head tag (clip_lin must not match clip_lin_ssl)."""
    return sorted(f for f in glob.glob(str(folder / f"{tag}_s*.json")) if re.fullmatch(rf"{tag}_s\d+\.json", Path(f).name))


def labels(R):
    return {d: np.load(R / "p1" / f"labels_{d}.npy") for d in SETS}


def run_dirs(R):
    """(folder, cache seed, head seed) of every available v2 run on P1."""
    out = []
    final = tagged(R / "v2_final", "ml_ssl")
    if final:
        out += [(R / "v2_final", 0, int(Path(f).stem.split("_s")[-1])) for f in final]
    elif (R / "v2" / "ml_ssl_s0.json").exists():
        out.append((R / "v2", 0, 0))
    out += [(R / "v2_confirm", 1, int(Path(f).stem.split("_s")[-1]))
            for f in tagged(R / "v2_confirm", "ml_ssl")]
    return out


def ensemble_run(folder: Path, seed: int, L: dict) -> dict:
    """Frame-level metrics of the member average; video metrics from tools/ensemble_results.py when present."""
    f = folder / f"{OURS2}_s{seed}.json"
    S = [np.load(folder / f"{t}_s{seed}.scores.npz") for t in MEMBERS]
    sc = {d: np.mean([s[d].astype(np.float64) for s in S], 0) for d in SETS}
    if f.exists():
        r = json.load(open(f)); r["scores"] = sc
        return r
    r = {"frame": {}, "ci": {}, "roc": {}, "video": {}, "scores": sc}
    for d in SETS:
        r["frame"][d] = binary_metrics(L[d], sc[d]); r["ci"][d] = bootstrap_auc_ci(L[d], sc[d])
        r["roc"][d] = roc_points(L[d], sc[d])
    return r


def ms(v):
    v = [x for x in v if x is not None]
    return [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="kaggle_out/results"); ap.add_argument("--inout", required=True)
    a = ap.parse_args()
    R = Path(a.results); O = json.load(open(a.inout, encoding="utf-8")); L = labels(R)
    runs = [(fo, cs, hs, ensemble_run(fo, hs, L)) for fo, cs, hs in run_dirs(R)]
    rs = [r for *_, r in runs]
    print("SpectraFuse-v2 runs:", [(fo.name, cs, hs) for fo, cs, hs, _ in runs])
    fr = [r["frame"] for r in rs]
    O["indomain"][OURS2] = {k: float(np.mean([f["DFF"][k] for f in fr])) for k in ["acc", "precision", "recall", "f1", "auc"]}
    O["p1_auc"][OURS2] = {d: ms([f[d]["auc"] for f in fr]) for d in TG}
    O["p1_auc_dff"] = {OURS2: ms([f["DFF"]["auc"] for f in fr])}
    O["p1_cls"][OURS2] = {k: float(np.mean([f[d][k] for f in fr for d in TG])) for k in ["acc", "precision", "recall", "f1"]}
    O["p1_ci"][OURS2] = {d: rs[0]["ci"][d] for d in SETS}
    O["p1_cls_t"][OURS2] = {d: {k: float(np.mean([f[d][k] for f in fr])) for k in ["precision", "recall", "f1", "ap", "eer"]}
                            for d in TG}
    O["n_seeds"][OURS2] = len(rs)
    O["v2_runs"] = [{"cache_seed": cs, "head_seed": hs, **{d: r["frame"][d]["auc"] for d in SETS}}
                    for fo, cs, hs, r in runs]
    for d in TG:
        O["roc"][d][OURS2] = rs[0]["roc"][d]
    vid = [r["video"]["WDF"]["auc"] for r in rs if r.get("video", {}).get("WDF")]
    if vid:
        O["p1_video_auc"][OURS2] = {"WDF": float(np.mean(vid))}
        O["v2_video_n"] = len(vid)
    # DeLong: SpectraFuse-v2 (first run) vs. every other detector on identical test images
    so = rs[0]["scores"]; O["delong_v2"] = {}
    for m in O["methods"]:
        sm = R / "p1" / f"{m}_s0.scores.npz"
        if sm.exists():
            sb = np.load(sm)
            O["delong_v2"][m] = {d: delong_test(L[d], so[d], sb[d])["p"] for d in TG}
    # pixel-level evaluation of the merged checkpoint: robustness, attacks, diagnostic
    px = R / "p1" / f"{OURS2}_s0.json"
    if px.exists():
        P = json.load(open(px))
        O["v2_pixel_frame"] = {d: P["frame"][d]["auc"] for d in P["frame"]}
        if "DFF" in P.get("robustness", {}):
            for kind, v in P["robustness"]["DFF"].items():
                O["robustness"].setdefault(kind, {"levels": v["levels"]})[OURS2] = v["auc"]
        if P.get("video", {}).get("WDF") and not vid:
            O["p1_video_auc"][OURS2] = {"WDF": P["video"]["WDF"]["auc"]}
    adv = R / "p1" / f"adv_{OURS2}_s0.json"
    if adv.exists():
        O["adversarial"][OURS2] = {k: json.load(open(adv))[k]["auc"] for k in ["clean", "fgsm", "pgd10"]}
    dg = R / "p1" / f"diag_{OURS2}.json"
    if dg.exists():
        O["diag_v2"] = json.load(open(dg))
    # ablation of the v2 design: every head variant over every run in which it was trained
    abl = []
    folders = [R / "v2", R / "v2_confirm"] + ([R / "v2_final"] if (R / "v2_final").exists() else [])
    for tag, aid, name, data in V2_ABL:
        vals = []
        for fo in folders:
            for f in tagged(fo, tag):
                if fo.name == "v2" and (R / "v2_final" / Path(f).name).exists():
                    continue  # the pilot run is repeated in v2_final
                vals.append({d: json.load(open(f))["frame"][d]["auc"] for d in SETS})
        if tag == OURS2:
            vals = [{d: r["frame"][d]["auc"] for d in SETS} for r in rs]
        if vals:
            row = {"id": aid, "tag": tag, "name": name, "data": data, "n": len(vals)}
            for d in SETS:
                row[d] = ms([v[d] for v in vals])
            row["avg"] = ms([np.mean([v[d] for d in TG]) for v in vals])
            abl.append(row)
    O["ablation_v2"] = abl
    # attention over CLIP layers (B5 member, mean over runs) and embedding of the B5 member
    tw = [json.load(open(f))["token_weights"] for fo in folders for f in tagged(fo, "ml_ssl")]
    O["layer_weights"] = {d: {c: np.mean([t[d][c] for t in tw], 0).tolist() for c in ("real", "fake")} for d in SETS}
    emb = sorted(glob.glob(str(R / "v2" / "ml_ssl_s0.*.embed.npz")))
    if emb:
        from sklearn.manifold import TSNE
        rng = np.random.default_rng(0); Z, H, E, G = [], [], [], []
        for f in emb:
            z = np.load(f, allow_pickle=True); name = Path(f).name.split(".")[1]
            sel = np.arange(min(400, len(z["label"])))
            E.append(z["embed"][sel]); G += ["Real" if l == 0 else f"Fake: {name}" for l in z["label"][sel]]
            for lab, grp in ((0, "Real"), (1, f"Fake: {name}")):
                idx = np.flatnonzero(z["label"] == lab)
                if grp == "Real" and "Real" in H:
                    continue
                idx = rng.choice(idx, min(1500, len(idx)), replace=False)
                Z.append(z["embed"][idx]); H += [grp] * len(idx)
        xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(np.concatenate(E))
        O["tsne_v2"] = {"x": xy[:, 0].tolist(), "y": xy[:, 1].tolist(), "group": G}
        Z = np.concatenate(Z).astype(np.float32); Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8; H = np.array(H)
        cr = Z[H == "Real"].mean(0); cr /= np.linalg.norm(cr)
        S = Z @ Z.T; np.fill_diagonal(S, -np.inf); nn = np.argsort(-S, axis=1)[:, :10]
        O["embed_stats_v2"] = {g: {"dist_real_centroid": float(np.mean(1 - Z[H == g] @ cr)),
                                   "knn_real_share": float(np.mean(H[nn[H == g]] == "Real")), "n": int((H == g).sum())}
                               for g in sorted(set(H))}
    # P2 (leave one generator out)
    lg = {}
    for g in ("INS", "T2I", "INP"):
        for tag in ("sfv2", "clip_lin", "ml_ssl", "clip_lin_ssl", "ml_ss", "ml"):
            v = [json.load(open(f))["frame"]["HELD"]["auc"] for f in tagged(R / "v2_logo" / g, tag)]
            if v:
                lg.setdefault(tag, {})[g] = ms(v)
    O["logo_v2"] = {t: v for t, v in lg.items() if len(v) == 3}
    O["methods"] = [m for m in O["methods"] if m != OURS2] + [OURS2]
    json.dump(O, open(a.inout, "w", encoding="utf-8"), indent=1)
    print("updated", a.inout, "| v2 runs:", len(rs), "| P2 v2 heads:", list(O["logo_v2"]),
          "| P2 baselines:", list(O.get("logo", {})))


if __name__ == "__main__":
    main()
