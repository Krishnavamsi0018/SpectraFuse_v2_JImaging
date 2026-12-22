"""Kaggle kernel 4: SBI and transformer / CLIP baselines under protocol P1 (seed 0)."""
import sys, glob, os
sys.path.insert(0, os.path.dirname(glob.glob("/kaggle/input/**/kaggle/common.py", recursive=True)[0]))
from common import setup, train_eval
code, mgf = setup()
train_eval("univfd", "configs/transformer_p1.yaml", model="univfd", extra="lr_backbone=1e-3 epochs=10", attack=True, mgf=mgf)
train_eval("sbi", "configs/sbi_p1.yaml")
train_eval("swin_t", "configs/transformer_p1.yaml", model="swin_t")
train_eval("vit_b16", "configs/transformer_p1.yaml", model="vit_b16", robustness=False)
