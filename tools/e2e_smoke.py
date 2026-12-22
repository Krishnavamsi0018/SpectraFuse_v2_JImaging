"""End-to-end pipeline check on a tiny synthetic manifest (no real data needed):
builds real/fake crops from matplotlib's public-domain sample portrait, trains SpectraFuse for one
epoch on CPU, then evaluates.  python tools/e2e_smoke.py <workdir>"""
import csv, os, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spectrafuse.data.augment import spectral_artifact_synthesis, self_blend

work = Path(sys.argv[1]); (work / "img").mkdir(parents=True, exist_ok=True)
src = np.asarray(Image.open(Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg").convert("RGB"))
rng = np.random.default_rng(0); rows = []
for split, n in [("train", 6), ("val", 4), ("test", 4)]:
    for i in range(n):
        y0, x0 = rng.integers(0, 60, 2)
        real = np.asarray(Image.fromarray(src[y0:y0 + 440, x0:x0 + 440]).resize((256, 256)))
        p = f"img/{split}_real_{i}.png"; Image.fromarray(real).save(work / p)
        rows.append(dict(path=p, label=0, dataset="toy", method="real", family="real", split=split, video_id=f"r{i}",
                         identity=str(i), frame_idx=0, landmarks=""))
        fake = spectral_artifact_synthesis(real, rng)[0] if i % 2 else self_blend(real, rng)[0]
        p = f"img/{split}_fake_{i}.png"; Image.fromarray(fake).save(work / p)
        rows.append(dict(path=p, label=1, dataset="toy", method="sas" if i % 2 else "blend", family="FS", split=split,
                         video_id=f"f{i}", identity=str(i), frame_idx=0, landmarks=""))
with open(work / "toy.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
cfg = open(Path(__file__).resolve().parents[1] / "configs" / "spectrafuse_p1.yaml").read()
cfg = (cfg.replace("/data/mgf/ffpp_c23_train.csv", str(work / "toy.csv").replace("\\", "/"))
          .replace("/data/mgf/ffpp_c23_val.csv", str(work / "toy.csv").replace("\\", "/"))
          .replace("out_dir: runs/p1", f"out_dir: {str(work / 'runs').replace(chr(92), '/')}")
          .replace("reals_per_batch: 16", "reals_per_batch: 2").replace("epochs: 30", "epochs: 1").replace("epochs: 20", "epochs: 1")
          .replace("workers: 8", "workers: 0") + "pretrained: false\n")
(work / "toy.yaml").write_text(cfg)
(work / "bench.yaml").write_text(f"test_sets:\n  FFPP: {str(work / 'toy.csv').replace(chr(92), '/')}\n")
root = Path(__file__).resolve().parents[1]
subprocess.run([sys.executable, "train.py", "--config", str(work / "toy.yaml")], cwd=root, check=True)
subprocess.run([sys.executable, "evaluate.py", "--ckpt", str(work / "runs" / "spectrafuse_s0" / "best.pt"),
                "--bench", str(work / "bench.yaml"), "--out", str(work / "res" / "spectrafuse_s0.json"),
                "--workers", "0"], cwd=root, check=True)
print("E2E OK")
