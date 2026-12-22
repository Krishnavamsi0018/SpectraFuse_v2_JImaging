"""Kaggle kernel 2: SpectraFuse under protocol P1 (seed 0) + evaluation, robustness, white-box attack."""
import sys, glob, os
sys.path.insert(0, os.path.dirname(glob.glob("/kaggle/input/**/kaggle/common.py", recursive=True)[0]))
from common import setup, train_eval, sh, WORK
code, mgf = setup()
sh(f"python tools/dump_labels.py --bench configs/mgf_bench.yaml --out {WORK}/results/p1")
train_eval("spectrafuse", "configs/spectrafuse_p1.yaml", extra=f"monitor_manifest={mgf}/test_WDF.csv",
           keep_ckpt=True, attack=True, mgf=mgf)
