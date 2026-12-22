"""Kaggle kernel 3: CNN baselines under protocol P1 (seed 0)."""
import sys, glob, os
sys.path.insert(0, os.path.dirname(glob.glob("/kaggle/input/**/kaggle/common.py", recursive=True)[0]))
from common import setup, train_eval
code, mgf = setup()
train_eval("efficientnet_b4", "configs/baseline_p1.yaml", model="efficientnet_b4", keep_ckpt=True, attack=True, mgf=mgf)
train_eval("xception", "configs/baseline_p1.yaml", model="xception", attack=True, mgf=mgf)
train_eval("resnet50", "configs/baseline_p1.yaml", model="resnet50")
train_eval("mesoinception4", "configs/baseline_p1.yaml", model="mesoinception4", robustness=False)
