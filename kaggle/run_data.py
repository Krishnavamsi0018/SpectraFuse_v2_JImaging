"""Kaggle kernel 1/4: download the open MGF-Bench sources inside Kaggle and build the face-crop manifests.
Input: private dataset 'spectrafuse-code'. Output: /kaggle/working/mgf_shards (one .tar per
dataset/split/method + the protocol CSVs). Kaggle does not keep ~10^5 loose output files, so the crops are
built in /tmp/mgf and packed; the training kernels unpack them again (see common.setup)."""
import glob
import os
import shutil
import subprocess
import tarfile
import time
import zipfile

T0 = time.time()


def sh(cmd):
    print(f"[{(time.time() - T0) / 60:6.1f} min] + {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


INPUT = os.environ.get("SF_INPUT", "/kaggle/input")
MGF, RAW = "/tmp/mgf", "/tmp/raw"
OUT = os.environ.get("SF_SHARDS", "/kaggle/working/mgf_shards")  # Colab: a folder on Google Drive
def _built():
    return os.path.exists(f"{OUT}/test_WDF.csv") and bool(glob.glob(f"{OUT}/*.tar"))


LOCK = f"{OUT}/.building"
if not _built() and os.path.exists(LOCK) and time.time() - os.path.getmtime(LOCK) < 900:
    # another notebook (same Drive folder) is building the data right now: wait for it instead of clashing
    print("another session is building the data; waiting for it to finish ...", flush=True)
    while not _built() and os.path.exists(LOCK) and time.time() - os.path.getmtime(LOCK) < 900:
        time.sleep(120)
if _built():
    print("MGF shards already built in", OUT, flush=True)
    raise SystemExit(0)
os.makedirs(OUT, exist_ok=True)
open(LOCK, "w").write(time.ctime())


def _heartbeat():  # keep the lock fresh while this build is alive (a dead build's lock expires after 15 min)
    while os.path.exists(LOCK):
        os.utime(LOCK, None)
        time.sleep(300)


import threading  # noqa: E402
threading.Thread(target=_heartbeat, daemon=True).start()
code_init = glob.glob(f"{INPUT}/**/spectrafuse/__init__.py", recursive=True)[0]
shutil.copytree(os.path.dirname(os.path.dirname(code_init)), "/tmp/code", dirs_exist_ok=True)
os.chdir("/tmp/code")
sh("pip -q install facexlib face-alignment huggingface_hub")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
os.makedirs(MGF, exist_ok=True); os.makedirs(RAW, exist_ok=True)
from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402

# ---------------- DeepFakeFace (~5 GB)
for z in ["wiki.zip", "insight.zip", "text2img.zip", "inpainting.zip"]:
    p = hf_hub_download("OpenRL/DeepFakeFace", z, repo_type="dataset", local_dir=f"{RAW}/zips")
    zipfile.ZipFile(p).extractall(f"{RAW}/dff/{z[:-4]}")
    os.remove(p)
    print("extracted", z, flush=True)
sh(f"python tools/make_items.py dff --root {RAW}/dff --out items/dff.json")
sh(f"python -m spectrafuse.data.preprocess --items items/dff.json --out {MGF} --size 256")
shutil.rmtree(f"{RAW}/dff", ignore_errors=True)

# ---------------- WildDeepfake official test split (~10 GB of archives)
snapshot_download("xingjunm/WildDeepfake", repo_type="dataset", local_dir=f"{RAW}/wdf_tar",
                  allow_patterns=["deepfake_in_the_wild/real_test/*", "deepfake_in_the_wild/fake_test/*"])
for t in sorted(glob.glob(f"{RAW}/wdf_tar/deepfake_in_the_wild/*_test/*.tar.gz")):
    cls = t.split("/")[-2]
    dst = f"{RAW}/wdf/{cls}/{os.path.basename(t)[:-7]}"
    os.makedirs(dst, exist_ok=True)
    with tarfile.open(t) as tf:
        tf.extractall(dst)
    os.remove(t)
sh(f"python tools/make_items.py wdf --root {RAW}/wdf --max-frames 16 --out items/wdf.json")
sh(f"python -m spectrafuse.data.preprocess --items items/wdf.json --out {MGF} --size 256")
shutil.rmtree(RAW, ignore_errors=True)

# ---------------- protocol manifests (DFDC is processed by run_dfdc.py, which needs the competition rules accepted)
sh(f"python tools/split_manifests.py --dff {MGF}/dff.csv --wdf {MGF}/wdf.csv --out {MGF}")
sh(f"du -sh {MGF}")

# ---------------- pack: few large files instead of ~10^5 loose ones
os.makedirs(OUT, exist_ok=True)
for leaf in sorted(glob.glob(f"{MGF}/*/*/*/")):
    rel = os.path.relpath(leaf, MGF)
    name = rel.replace(os.sep, "__") + ".tar"
    with tarfile.open(f"{OUT}/{name}", "w") as tf:
        tf.add(leaf, arcname=rel)
    shutil.rmtree(leaf)
    print("packed", name, f"{os.path.getsize(f'{OUT}/{name}') / 2**30:.2f} GB", flush=True)
for c in glob.glob(f"{MGF}/*.csv"):
    shutil.copy(c, OUT)
if os.path.exists(LOCK):
    os.remove(LOCK)
sh(f"ls -la {OUT} && du -sh {OUT}")
print(f"done in {(time.time() - T0) / 3600:.2f} h", flush=True)
