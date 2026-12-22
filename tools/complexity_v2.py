"""Add the SpectraFuse-v2 detector (frozen CLIP ViT-L/14 + layer-token head + final-embedding head) to the measured
complexity file, with the same procedure as complexity.py (256x256 input, batch 1, CPU).

    SF_TEST_RANDOM_CLIP=1 python tools/complexity_v2.py --inp ../paper_build/complexity_measured.json --out ../paper_build/complexity_v2.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import complexity as C  # noqa: E402
from spectrafuse.models import build_model  # noqa: E402
from spectrafuse.models.spectrafuse_v2 import HeadConfig  # noqa: E402
from dataclasses import asdict  # noqa: E402


def main():
    """FLOPs: torch's FlopCounterMode does not trace through the forward hooks of the multi-layer CLIP wrapper, so the
    count is that of the frozen CLIP image tower (measured for UnivFD with complexity.py, identical backbone and input)
    plus the separately counted heads. Latency and parameters are measured on the full detector."""
    import time
    from torch.utils.flop_counter import FlopCounterMode
    from spectrafuse.models.spectrafuse_v2 import FusionHead
    ap = argparse.ArgumentParser(); ap.add_argument("--inp", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = json.load(open(a.inp))
    hc = [HeadConfig(mode="layers"), HeadConfig(mode="final")]
    m = build_model("spectrafuse_v2", heads=[asdict(h) for h in hc]).eval()
    x = torch.randn(1, 3, 256, 256)
    head_flops = 0
    for h in hc:  # counted with autograd enabled (the counter's module tracker needs grad_fn)
        fh = FusionHead(h).eval(); fc = FlopCounterMode(display=False)
        with fc:
            fh(cls=torch.randn(1, 12, 1024), final=torch.randn(1, 768))
        head_flops += fc.get_total_flops()
    with torch.no_grad():
        for _ in range(5):
            m(x)
        t = time.perf_counter()
        for _ in range(30):
            m(x)
        lat = (time.perf_counter() - t) / 30 * 1000
    u = res["models"]["univfd"]
    # re-measure the UnivFD latency in the same session, so that the two CLIP-based detectors are compared fairly
    um = build_model("univfd", pretrained=False).eval(); lat_u = []
    with torch.no_grad():
        for _ in range(5):
            um(x)
        t = time.perf_counter()
        for _ in range(30):
            um(x)
        u["latency_ms_same_session"] = (time.perf_counter() - t) / 30 * 1000
    r = {"params_M": sum(p.numel() for p in m.parameters()) / 1e6,
         "trainable_params_M": sum(p.numel() for n, p in m.named_parameters() if not n.startswith("clip.")) / 1e6,
         "gflops": u["gflops"] + head_flops / 1e9, "gmacs": u["gmacs"] + head_flops / 2e9, "head_gmacs": head_flops / 2e9,
         "latency_ms": lat}
    res["models"]["sfv2"] = r
    print({k: round(v, 4) for k, v in r.items()})
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
