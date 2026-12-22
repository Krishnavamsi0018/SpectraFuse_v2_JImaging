"""End-to-end check of the open-data pipeline on a tiny mock DeepFakeFace tree (no downloads):
make_items(dff) -> preprocess (pre-cropped path) -> split_manifests -> train SpectraFuse + SBI baseline -> evaluate.
    python tools/e2e_open_smoke.py <workdir>"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from spectrafuse.data.augment import spectral_artifact_synthesis, self_blend  # noqa: E402

work = Path(sys.argv[1]); dff = work / "dff"
src = np.asarray(Image.open(Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg").convert("RGB"))
rng = np.random.default_rng(0)
for folder in ["05", "12", "85", "95"]:  # train, train, val, test buckets
    for i in range(3):
        y0, x0 = rng.integers(0, 60, 2)
        real = np.asarray(Image.fromarray(src[y0:y0 + 440, x0:x0 + 440]).resize((256, 256)))
        for sub, im in [("wiki", real), ("insight", self_blend(real, rng)[0]),
                        ("text2img", spectral_artifact_synthesis(real, rng)[0]),
                        ("inpainting", self_blend(real, rng)[0])]:
            p = dff / sub / folder / f"img{i}.jpg"; p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(im).save(p)
py = sys.executable
run = lambda *a: subprocess.run([py, *a], cwd=root, check=True)
run("tools/make_items.py", "dff", "--root", str(dff), "--out", str(work / "items.json"))
items = json.load(open(work / "items.json"))
for it in items:
    it["cropped"] = True  # mock images are already face crops (skips the face detector)
json.dump(items, open(work / "items.json", "w"))
run("-m", "spectrafuse.data.preprocess", "--items", str(work / "items.json"), "--out", str(work / "mgf"))
run("tools/split_manifests.py", "--dff", str(work / "mgf" / "items.csv"), "--out", str(work / "mgf"))
W = str(work).replace("\\", "/")
for name, cfg in [("spectrafuse", "configs/spectrafuse_p1.yaml"), ("sbi", "configs/sbi_p1.yaml")]:
    s = (root / cfg).read_text().replace("/data/mgf", f"{W}/mgf").replace("out_dir: runs/p1", f"out_dir: {W}/runs")
    s = s.replace("reals_per_batch: 16", "reals_per_batch: 2").replace("reals_per_batch: 32", "reals_per_batch: 2")
    s = s.replace("epochs: 30", "epochs: 1").replace("epochs: 20", "epochs: 1").replace("workers: 8", "workers: 0") + "pretrained: false\n"
    (work / f"{name}.yaml").write_text(s)
    run("train.py", "--config", str(work / f"{name}.yaml"), "--tag", name)
(work / "bench.yaml").write_text(f"test_sets:\n  DFF: {W}/mgf/test_DFF.csv\n  T2I: {W}/mgf/test_T2I.csv\n")
for name in ["spectrafuse", "sbi"]:
    run("evaluate.py", "--ckpt", f"{W}/runs/{name}_s0/best.pt", "--bench", str(work / "bench.yaml"),
        "--out", f"{W}/res/{name}_s0.json", "--workers", "0")
print("OPEN-DATA E2E OK")
