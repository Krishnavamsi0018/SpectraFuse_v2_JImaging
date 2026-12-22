"""Merge fusion-head checkpoints written by train_head.py --save-ckpt into one pixel-level SpectraFuse-v2 detector
whose output is the averaged probability of the heads (they share one frozen CLIP pass).

    python tools/make_ensemble_ckpt.py --ckpts ml_ssl.pt clip_lin_ssl.pt --out spectrafuse_v2_s0.pt
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sd, heads, expert = {}, [], {}
    for i, p in enumerate(a.ckpts):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        heads.append(ck["cfg"]["head"])
        for k, v in ck["model"].items():
            if k.startswith("head."):
                sd[f"heads.{i}.{k[5:]}"] = v
            elif k.startswith("expert."):
                sd[k] = v; expert = ck["cfg"].get("expert") or expert
    cfg = {"model": "spectrafuse_v2", "img_size": 256, "heads": heads, "expert": expert, "members": a.ckpts}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": sd, "cfg": cfg, "epoch": None}, a.out)
    print(f"ensemble of {len(heads)} heads -> {a.out}")


if __name__ == "__main__":
    main()
