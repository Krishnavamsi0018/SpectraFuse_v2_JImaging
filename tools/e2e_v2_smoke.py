"""Offline end-to-end check of the SpectraFuse-v2 pipeline on a toy manifest (random CLIP weights):
reconstructions -> cache_features -> train_head (+ checkpoint) -> evaluate.py on the pixel-level model.
The cached-feature scores and the pixel-level scores must agree.   python tools/e2e_v2_smoke.py <workdir> <expert.pt>"""
import csv, json, os, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spectrafuse.data.augment import self_blend

work = Path(sys.argv[1]); expert = sys.argv[2]; (work / "img").mkdir(parents=True, exist_ok=True)
src = np.asarray(Image.open(Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg").convert("RGB"))
rng = np.random.default_rng(0); rows = []
for split, n in [("train", 6), ("val", 4), ("test", 6)]:
    for i in range(n):
        y0, x0 = rng.integers(0, 60, 2)
        real = np.asarray(Image.fromarray(src[y0:y0 + 440, x0:x0 + 440]).resize((256, 256)))
        p = f"img/{split}_real_{i}.png"; Image.fromarray(real).save(work / p)
        rows.append(dict(path=p, label=0, dataset="toy", method="real", family="real", split=split, video_id=f"r{i}",
                         identity=str(i), frame_idx=0, landmarks=""))
        p = f"img/{split}_fake_{i}.png"; Image.fromarray(self_blend(real, rng)[0]).save(work / p)
        rows.append(dict(path=p, label=1, dataset="toy", method="INS", family="FS", split=split, video_id=f"f{i // 2}",
                         identity=str(i), frame_idx=0, landmarks=""))
with open(work / "toy.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
man = str(work / "toy.csv").replace("\\", "/")
(work / "bench.yaml").write_text(f"test_sets:\n  A: {man}\n  B: {man}\n")
root = Path(__file__).resolve().parents[1]; env = {**os.environ, "SF_TEST_RANDOM_CLIP": "1"}
run = lambda *a: subprocess.run([sys.executable, *a], cwd=root, check=True, env=env)  # noqa: E731
run("tools/make_recon.py", "--manifest", man, "--out", str(work / "recon"), "--ae", "taef1", "--device", "cpu", "--bs", "4")
run("cache_features.py", "--train-manifest", man, "--bench", str(work / "bench.yaml"), "--expert-ckpt", expert,
    "--recon-root", str(work / "recon"), "--aes", "taef1", "--views", "2", "--out", str(work / "cache"),
    "--workers", "0", "--reals-per-batch", "3", "--seed", "1")
for tag, extra in [("lin", ["--mode", "final"]), ("v2", ["--expert", "--final-token", "--seed", "1", "--pseudo", "sbi", "sas", "ldr",
                                                          "--save-ckpt", str(work / "v2.pt"), "--expert-ckpt", expert])]:
    run("train_head.py", "--cache", str(work / "cache"), "--tag", tag, "--out-dir", str(work / "res"), "--epochs", "2",
        "--bs", "8", *extra)
run("evaluate.py", "--ckpt", str(work / "v2.pt"), "--bench", str(work / "bench.yaml"), "--out",
    str(work / "res_pix" / "v2_s0.json"), "--workers", "0")
a = np.load(work / "res" / "v2_s1.scores.npz")["A"]; b = np.load(work / "res_pix" / "v2_s0.scores.npz")["A"]
print("max |cached - pixel| score difference:", float(np.abs(a - b).max()))
assert np.abs(a - b).max() < 2e-3, "cached and pixel-level scores disagree"
# final detector: two heads (layer tokens + final embedding) merged into one pixel-level checkpoint
for tag, extra in [("m", ["--pseudo", "sbi", "sas", "ldr"]), ("l", ["--mode", "final", "--pseudo", "sbi", "sas", "ldr"])]:
    run("train_head.py", "--cache", str(work / "cache"), "--tag", tag, "--out-dir", str(work / "res"), "--epochs", "2",
        "--bs", "8", "--save-ckpt", str(work / f"h_{tag}.pt"), *extra)
run("tools/ensemble_results.py", "--cache", str(work / "cache"), "--res-dir", str(work / "res"), "--tags", "m", "l",
    "--name", "ens")
run("tools/make_ensemble_ckpt.py", "--ckpts", str(work / "h_m.pt"), str(work / "h_l.pt"), "--out", str(work / "ens.pt"))
run("evaluate.py", "--ckpt", str(work / "ens.pt"), "--bench", str(work / "bench.yaml"), "--out",
    str(work / "res_pix" / "ens_s0.json"), "--workers", "0")
a = np.load(work / "res" / "ens_s0.scores.npz")["A"]; b = np.load(work / "res_pix" / "ens_s0.scores.npz")["A"]
print("ensemble max |cached - pixel| score difference:", float(np.abs(a - b).max()))
assert np.abs(a - b).max() < 2e-3, "ensemble: cached and pixel-level scores disagree"
print("E2E V2 OK")
