"""Degradation diagnostic (paper Table 'diag'): AUC and the share of real / fake faces flagged as fake (p >= 0.5)
under down-scaling around 0.5 and strong blur, on the same seeded 500 real + 500 fake DFF test faces as the
SpectraFuse-v1 / EfficientNet-B4 diagnostic.

    python tools/degradation_diag.py --manifest /tmp/mgf/test_DFF.csv --ckpt sfv2=ckpt/sfv2_s0.pt --out diag_v2.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spectrafuse.data.datasets import EvalDataset, read_manifest  # noqa: E402
from spectrafuse.metrics import binary_metrics  # noqa: E402
from spectrafuse.models import load_checkpoint  # noqa: E402

LEVELS = [("none", 0)] + [("resize", s) for s in (0.6, 0.55, 0.5, 0.45, 0.4, 0.35)] + [("blur", s) for s in (2.0, 3.0, 4.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n", type=int, default=500, help="faces per class (500 = the published diagnostic)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = read_manifest(a.manifest); rng = np.random.default_rng(0)
    lab = np.array([r["label"] for r in rows])
    sel = np.concatenate([rng.choice(np.flatnonzero(lab == v), a.n, replace=False) for v in (0, 1)])
    rows = [rows[i] for i in sel]; y = np.array([r["label"] for r in rows])
    out = {"n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()), "results": {}}
    for spec in a.ckpt:
        name, path = spec.split("=", 1)
        model, _ = load_checkpoint(path, dev); model.eval()
        out["results"][name] = []
        for deg in LEVELS:
            dl = DataLoader(EvalDataset(rows, 256, None if deg[0] == "none" else deg), batch_size=32,
                            num_workers=a.workers)
            p = []
            with torch.no_grad(), torch.autocast("cuda", enabled=dev.type == "cuda"):
                for x, _, _ in dl:
                    p.append(torch.sigmoid(model(x.to(dev))["logit"].float()).cpu().numpy())
            p = np.concatenate(p); mt = binary_metrics(y, p)
            r = {"kind": deg[0], "level": deg[1], "auc": mt["auc"], "p_real": float(p[y == 0].mean()),
                 "p_fake": float(p[y == 1].mean()), "frac_real_flagged": float((p[y == 0] >= 0.5).mean()),
                 "frac_fake_flagged": float((p[y == 1] >= 0.5).mean())}
            out["results"][name].append(r); print(name, deg, json.dumps(r), flush=True)
            json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
