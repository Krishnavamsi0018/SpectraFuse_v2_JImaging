"""Parameter count, FLOPs (torch.utils.flop_counter) and latency at 256x256, batch 1.

    python complexity.py --out ../paper_build/complexity_measured.json [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from spectrafuse.models import build_model

MODELS = ["meso4", "mesoinception4", "resnet50", "xception", "efficientnet_b4", "vit_b16", "swin_t", "univfd", "spectrafuse"]


def measure(name: str, device: torch.device, size: int = 256, reps: int = 30) -> dict:
    m = build_model(name, pretrained=False).to(device).eval()
    x = torch.randn(1, 3, size, size, device=device)
    params = sum(p.numel() for p in m.parameters())
    with torch.no_grad():
        fc = FlopCounterMode(display=False)
        with fc:
            m(x)
        flops = fc.get_total_flops()  # counts 2 FLOPs per multiply-accumulate
        for _ in range(5):
            m(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            m(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat = (time.perf_counter() - t) / reps * 1000
    return {"params_M": params / 1e6, "gflops": flops / 1e9, "gmacs": flops / 2e9, "latency_ms": lat}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    res = {"device": a.device, "cpu": platform.processor(), "torch": torch.__version__,
           "threads": torch.get_num_threads(), "models": {}}
    for n in MODELS:
        res["models"][n] = measure(n, dev)
        print(n, {k: round(v, 3) for k, v in res["models"][n].items()})
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
