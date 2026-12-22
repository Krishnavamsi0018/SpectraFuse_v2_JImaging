"""Write labels_<set>.npy (same row order as evaluate.py) for the DeLong tests in aggregate.py.

    python tools/dump_labels.py --bench configs/mgf_bench.yaml --out results/p1
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spectrafuse.data.datasets import read_manifest  # noqa: E402
from spectrafuse.utils import load_yaml  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bench", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
Path(a.out).mkdir(parents=True, exist_ok=True)
for name, man in load_yaml(a.bench)["test_sets"].items():
    y = np.array([r["label"] for r in read_manifest(man, "test")], dtype=np.int8)
    np.save(Path(a.out) / f"labels_{name}.npy", y)
    print(name, len(y))
