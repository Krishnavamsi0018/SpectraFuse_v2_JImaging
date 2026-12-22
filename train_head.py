"""Stage 2 of SpectraFuse-v2: train the fusion head on cached stream outputs (cache_features.py) and evaluate it.

    python train_head.py --cache /tmp/cache/p1 --tag v2 --out-dir results/p1 --mode layers --expert \
        --pseudo sbi sas ldr --save-ckpt ckpt/spectrafuse_v2_s0.pt --expert-ckpt /tmp/ckpt/spectrafuse_s0.pt

The result file has the schema of evaluate.py (frame / video metrics, bootstrap CIs, ROC points, raw scores), so
aggregate.py treats the head like any other model. The fixed schedule (no early stopping) uses the last epoch.
--save-ckpt writes a pixel-level SpectraFuse-v2 checkpoint (fusion head + expert weights; CLIP weights are public)
that evaluate.py and attack_eval.py load for the robustness and adversarial tests.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from spectrafuse.losses import spectrafuse_loss
from spectrafuse.metrics import binary_metrics, bootstrap_auc_ci, roc_points, video_level
from spectrafuse.models.spectrafuse_v2 import FusionHead, HeadConfig

PSEUDO = {"sbi": lambda t: t == 1, "sas": lambda t: t == 2, "ldr": lambda t: t >= 10}


def load_split(folder: Path, use_expert: bool, idx=None):
    meta = dict(np.load(folder / "meta.npz", allow_pickle=False))
    n = int(meta["n"])
    sel = np.arange(n) if idx is None else idx
    arr = lambda name: torch.from_numpy(np.ascontiguousarray(np.load(folder / name, mmap_mode="r")[:n][sel]))  # noqa: E731
    X = {"cls": arr("cls.npy"), "final": arr("final.npy")}
    if use_expert:
        X["expert"] = arr("expert.npy")
    meta = {k: (v[:n][sel] if getattr(v, "ndim", 0) else v) for k, v in meta.items()}
    return X, meta


def batches(X, idx, device):
    return {k: v[idx].to(device, non_blocking=True) for k, v in X.items()}


@torch.no_grad()
def predict(head, X, device, bs=2048):
    head.eval()
    n = len(next(iter(X.values())))
    p, emb, w = np.zeros(n, np.float32), [], []
    for i in range(0, n, bs):
        o = head(**batches(X, slice(i, i + bs), device))
        p[i:i + bs] = torch.sigmoid(o["logit"].float()).cpu().numpy()
        if "embed" in o:
            emb.append(o["embed"].float().cpu().numpy())
        if head.__dict__.get("last_weights") is not None and head.cfg.mode == "layers":
            w.append(head.last_weights.float().cpu().numpy())
    return p, (np.concatenate(emb) if emb else None), (np.concatenate(w) if w else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="layers", choices=["layers", "final"])
    ap.add_argument("--expert", action="store_true"); ap.add_argument("--pseudo", nargs="*", default=[])
    ap.add_argument("--final-token", action="store_true", help="layers mode: also attend to the final CLIP embedding")
    ap.add_argument("--drop-expert", type=float, default=0.5); ap.add_argument("--lam-con", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--save-ckpt", default=None); ap.add_argument("--expert-ckpt", default=None)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = Path(a.cache); t0 = time.time()

    meta = dict(np.load(cache / "train" / "meta.npz"))
    n = int(meta["n"]); t = meta["type"][:n]
    keep = (t == 0) | ((t >= 3) & (t < 10))  # real faces + dataset fakes (type ids 3..9)
    for p in a.pseudo:
        keep |= PSEUDO[p](t)
    idx = np.flatnonzero(keep)
    X, M = load_split(cache / "train", a.expert, idx)
    y = torch.from_numpy(M["label"].astype(np.float32)); ty = torch.from_numpy(M["type"].astype(np.int64))
    print(f"[{a.tag}] training samples: {len(idx)} (types {dict(zip(*np.unique(M['type'], return_counts=True)))})",
          flush=True)

    hc = HeadConfig(mode=a.mode, expert_dim=512 if a.expert else 0, drop_expert=a.drop_expert,
                    final_token=a.final_token and a.mode == "layers")
    head = FusionHead(hc).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * math.ceil(len(idx) / a.bs); warm = max(1, steps // 20); step = 0
    log = []
    for ep in range(a.epochs):
        head.train()
        perm = torch.randperm(len(idx)); tot = 0.0
        for i in range(0, len(idx), a.bs):
            b = perm[i:i + a.bs]
            f = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
            for g in opt.param_groups:
                g["lr"] = a.lr * f
            out = head(**batches(X, b, dev))
            L = spectrafuse_loss(out, y[b].to(dev), ty[b].to(dev), 0.0, a.lam_con if a.mode == "layers" else 0.0,
                                 0.1, a.label_smoothing)
            opt.zero_grad(set_to_none=True); L["total"].backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0); opt.step()
            tot += float(L["total"]); step += 1
        Xv, Mv = load_split(cache / "val", a.expert)
        pv, _, _ = predict(head, Xv, dev)
        rec = {"epoch": ep + 1, "train_total": tot / math.ceil(len(idx) / a.bs),
               "val_auc": binary_metrics(Mv["label"], pv).get("auc"), "time_s": time.time() - t0}
        log.append(rec); print(json.dumps(rec), flush=True)

    # ---- evaluation on every cached test set
    res = {"model": "spectrafuse_v2" if a.mode == "layers" else "clip_linear", "tag": a.tag,
           "head": asdict(hc), "pseudo": a.pseudo, "train_log": log,
           "frame": {}, "video": {}, "ci": {}, "roc": {}, "robustness": {}}
    scores = {}
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for folder in sorted(cache.glob("test_*")):
        name = folder.name[5:]
        Xt, Mt = load_split(folder, a.expert)
        p, emb, w = predict(head, Xt, dev)
        yt = Mt["label"].astype(int)
        scores[name] = p
        res["frame"][name] = binary_metrics(yt, p)
        res["ci"][name] = bootstrap_auc_ci(yt, p)
        res["roc"][name] = roc_points(yt, p)
        vy, vp = video_level(yt, p, list(Mt["video"]))
        res["video"][name] = binary_metrics(vy, vp)
        if w is not None:
            res.setdefault("token_weights", {})[name] = {k: w[yt == v].mean(0).tolist()
                                                         for k, v in (("real", 0), ("fake", 1)) if (yt == v).any()}
        if emb is not None:
            sel = rng.choice(len(yt), size=min(2000, len(yt)), replace=False)
            np.savez_compressed(out_dir / f"{a.tag}_s{a.seed}.{name}.embed.npz", embed=emb[sel], label=yt[sel],
                                method=Mt["method"][sel])
    json.dump(res, open(out_dir / f"{a.tag}_s{a.seed}.json", "w"), indent=1)
    np.savez_compressed(out_dir / f"{a.tag}_s{a.seed}.scores.npz", **scores)
    print(f"[{a.tag}] " + json.dumps({k: round(v.get("auc", float("nan")), 4) for k, v in res["frame"].items()}),
          flush=True)

    if a.save_ckpt:  # pixel-level checkpoint: head + expert weights (CLIP comes from the public release)
        sd = {f"head.{k}": v.cpu() for k, v in head.state_dict().items()}
        cfg = {"model": "spectrafuse_v2", "img_size": 256, "head": asdict(hc), "expert": {}}
        if a.expert:
            from spectrafuse.models import model_kwargs
            ek = torch.load(a.expert_ckpt, map_location="cpu", weights_only=False)
            sd.update({f"expert.{k}": v for k, v in ek["model"].items()})
            cfg["expert"] = model_kwargs(ek["cfg"])
        Path(a.save_ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": sd, "cfg": cfg, "epoch": a.epochs}, a.save_ckpt)


if __name__ == "__main__":
    main()
