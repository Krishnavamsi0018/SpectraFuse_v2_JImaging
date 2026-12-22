"""Grad-CAM (Selvaraju et al., 2017) grid for SpectraFuse vs. a baseline.

    python visualize_gradcam.py --ckpt runs/p1/spectrafuse_s0/best.pt --baseline runs/p1/efficientnet_b4_s0/best.pt \
        --images list.txt --out ../paper_build/figures/fig_gradcam.png
`list.txt`: one "<path>\t<row label>" per line (e.g. 2 real + 1 per target family).
The paper builder inserts fig_gradcam.png automatically when the file exists.
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from spectrafuse.data.datasets import load_rgb, to_tensor
from spectrafuse.models import build_model
from train import MODEL_KEYS


def load(ck_path):
    ck = torch.load(ck_path, map_location="cpu", weights_only=False); cfg = ck["cfg"]
    mk = {k: v for k, v in cfg.items() if k in MODEL_KEYS} if cfg["model"] == "spectrafuse" else {}
    m = build_model(cfg["model"], pretrained=False, **mk); m.load_state_dict(ck["model"])
    return m.eval(), cfg


def last_conv(model):
    convs = [mod for mod in model.modules() if isinstance(mod, torch.nn.Conv2d)]
    return convs[-1]


def gradcam(model, x):
    layer = last_conv(model if not hasattr(model, "spatial_hi") else model.spatial_hi)
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    logit = model(x)["logit"].sum()
    model.zero_grad(); logit.backward()
    h1.remove(); h2.remove()
    w = grads["g"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().numpy(), float(torch.sigmoid(logit))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--baseline", required=True)
    ap.add_argument("--images", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ours, cfg = load(a.ckpt); base, _ = load(a.baseline)
    items = [l.rstrip("\n").split("\t") for l in open(a.images, encoding="utf-8") if l.strip()]
    fig, ax = plt.subplots(3, len(items), figsize=(2.0 * len(items), 6.2))
    for j, (p, lab) in enumerate(items):
        img = load_rgb(p, cfg["img_size"]); x = to_tensor(img)[None].requires_grad_(False)
        for i, (m, title) in enumerate([(None, lab), (base, "Baseline"), (ours, "SpectraFuse")]):
            ax[i, j].imshow(img); ax[i, j].axis("off")
            if m is None:
                ax[i, j].set_title(lab, fontsize=8)
                continue
            cam, prob = gradcam(m, x.clone())
            ax[i, j].imshow(cam, cmap="jet", alpha=0.45)
            ax[i, j].set_title(f"{title}: p(fake)={prob:.2f}", fontsize=7)
    plt.tight_layout(); plt.savefig(a.out, dpi=300)


if __name__ == "__main__":
    main()
