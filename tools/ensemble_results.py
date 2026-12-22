"""Results of the SpectraFuse-v2 detector (probability average of several fusion heads) from the cached-feature
scores that train_head.py wrote, in the evaluate.py schema.

    python tools/ensemble_results.py --cache /tmp/cache/p1 --res-dir results/v2 --tags ml_ssl clip_lin_ssl \
        --seed 0 --name sfv2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spectrafuse.metrics import binary_metrics, bootstrap_auc_ci, roc_points, video_level  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--res-dir", required=True)
    ap.add_argument("--tags", nargs="+", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="sfv2")
    a = ap.parse_args()
    R = Path(a.res_dir)
    S = [np.load(R / f"{t}_s{a.seed}.scores.npz") for t in a.tags]
    res = {"model": "spectrafuse_v2", "tag": a.name, "members": a.tags, "combine": "mean probability",
           "frame": {}, "video": {}, "ci": {}, "roc": {}, "robustness": {}}
    scores = {}
    for name in S[0].files:
        meta = np.load(Path(a.cache) / f"test_{name}" / "meta.npz", allow_pickle=False)
        n = int(meta["n"]); y = meta["label"][:n].astype(int)
        p = np.mean([s[name].astype(np.float64) for s in S], 0)
        assert len(p) == len(y), (name, len(p), len(y))
        scores[name] = p.astype(np.float32)
        res["frame"][name] = binary_metrics(y, p)
        res["ci"][name] = bootstrap_auc_ci(y, p)
        res["roc"][name] = roc_points(y, p)
        vy, vp = video_level(y, p, list(meta["video"][:n]))
        res["video"][name] = binary_metrics(vy, vp)
    json.dump(res, open(R / f"{a.name}_s{a.seed}.json", "w"), indent=1)
    np.savez_compressed(R / f"{a.name}_s{a.seed}.scores.npz", **scores)
    print(f"[{a.name} s{a.seed}] " + json.dumps({k: round(v["auc"], 4) for k, v in res["frame"].items()}))


if __name__ == "__main__":
    main()
