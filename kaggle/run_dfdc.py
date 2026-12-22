"""Kaggle kernel 1b: face crops + manifest for the DFDC labelled sample (needs the competition rules accepted)."""
import glob, os, shutil, subprocess
code_init = glob.glob("/kaggle/input/**/spectrafuse/__init__.py", recursive=True)[0]
shutil.copytree(os.path.dirname(os.path.dirname(code_init)), "/tmp/code", dirs_exist_ok=True)
os.chdir("/tmp/code")
sh = lambda c: (print("+", c, flush=True), subprocess.run(c, shell=True, check=True))
sh("pip -q install facexlib face-alignment opencv-python-headless")
OUT = "/kaggle/working/dfdc"
meta = glob.glob("/kaggle/input/**/train_sample_videos/metadata.json", recursive=True)[0]
sh(f"python tools/make_items.py dfdc --root {os.path.dirname(meta)} --out items/dfdc.json")
sh(f"python -m spectrafuse.data.preprocess --items items/dfdc.json --out {OUT} --frames 16 --size 256")
sh(f"python -c \"import csv;r=list(csv.DictReader(open('{OUT}/dfdc.csv')));w=csv.DictWriter(open('{OUT}/test_DFDC.csv','w',newline=''),fieldnames=r[0].keys());w.writeheader();w.writerows(r)\"")
sh(f"du -sh {OUT}")
