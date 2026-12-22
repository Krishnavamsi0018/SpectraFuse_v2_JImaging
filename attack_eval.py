"""White-box anti-forensic robustness: FGSM and L_inf PGD (Madry et al., 2018) at eps = 2/255.

    python attack_eval.py --ckpt runs/p1/spectrafuse_s0/best.pt --manifest /data/mgf/ffpp.csv \
        --out results/p1/adv_spectrafuse_s0.json --n 2000
Only fake frames are attacked (the attacker wants a fake to be classified as real); AUC is computed
on the clean real frames + the attacked fake frames.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from spectrafuse.data.datasets import MEAN, STD, EvalDataset, read_manifest
from spectrafuse.metrics import binary_metrics
from spectrafuse.models import load_checkpoint


def pgd(model, x, eps, alpha, steps, device):
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1); std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    x01 = (x * std + mean).detach()
    adv = x01.clone()
    if steps > 1:
        adv = (adv + torch.empty_like(adv).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        adv.requires_grad_(True)
        logit = model((adv - mean) / std)["logit"]
        loss = logit.sum()  # minimise the "fake" logit
        g, = torch.autograd.grad(loss, adv)
        adv = adv.detach() - alpha * g.sign()
        adv = torch.min(torch.max(adv, x01 - eps), x01 + eps).clamp(0, 1)
    return ((adv - mean) / std).detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--eps", type=float, default=2 / 255)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint(a.ckpt, device); model.eval()
    rows = read_manifest(a.manifest, "test")
    rng = np.random.default_rng(0)
    rows = [rows[i] for i in rng.choice(len(rows), min(a.n, len(rows)), replace=False)]
    dl = DataLoader(EvalDataset(rows, cfg["img_size"]), batch_size=32, num_workers=4)
    res = {}
    for name, (alpha, steps) in {"clean": (0, 0), "fgsm": (a.eps, 1), "pgd10": (a.eps / 4, 10)}.items():
        ys, ps = [], []
        for x, y, _ in dl:
            x = x.to(device)
            if steps:
                fake = y.to(device).bool()
                if fake.any():
                    x = x.clone(); x[fake] = pgd(model, x[fake], a.eps, alpha, steps, device)
            with torch.no_grad():
                ps.append(torch.sigmoid(model(x)["logit"].float()).cpu().numpy()); ys.append(y.numpy())
        m = binary_metrics(np.concatenate(ys), np.concatenate(ps))
        res[name] = {"auc": m.get("auc"), "acc": m["acc"], "recall": m["recall"]}
    json.dump({"model": cfg["model"], "eps": a.eps, **res}, open(a.out, "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main()
