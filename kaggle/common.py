"""Shared helpers for the training jobs (P1 / P2 / ablations) on Kaggle kernels or Google Colab.

Paths default to the Kaggle layout and can be overridden with environment variables (used by the Colab notebook):
    SF_INPUT   where the code (and, on Kaggle, the data kernel output) is found     [/kaggle/input]
    SF_MGF     folder holding the MGF manifests / .tar shards (skips the search)   [search under SF_INPUT]
    SF_WORK    persistent output: results/, runs/ (logs), ckpt/                     [/kaggle/working]
    SF_RUNS    training run folders (last.pt for resume, best.pt)                   [/tmp/runs]
"""
import glob
import os
import shutil
import subprocess
import tarfile
import time

T0 = time.time()
INPUT = os.environ.get("SF_INPUT", "/kaggle/input")
WORK = os.environ.get("SF_WORK", "/kaggle/working")
RUNS = os.environ.get("SF_RUNS", "/tmp/runs")
MGF = None
WORKERS = int(os.environ.get("SF_WORKERS", max(2, min(10, (os.cpu_count() or 4) - 1))))  # loader processes
EXTRA = os.environ.get("SF_EXTRA_SET", "")  # testing only: config overrides appended to every training run


def sh(cmd, check=True):
    lane = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    print(f"[{(time.time() - T0) / 60:6.1f} min]{' gpu' + lane if lane else ''} + {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True)
    if check and r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode}): {cmd}")
    return r.returncode


def unpack_mgf(src, dst="/tmp/mgf"):
    """The data kernel saves the crops as .tar shards next to the CSVs; unpack them to local disk."""
    shards = sorted(glob.glob(f"{src}/*.tar"))
    if not shards:
        return src  # loose layout (local runs)
    os.makedirs(dst, exist_ok=True)
    if os.path.exists(f"{dst}/.unpacked"):
        return dst
    for t in shards:
        with tarfile.open(t) as tf:
            tf.extractall(dst, filter="data")
    for c in glob.glob(f"{src}/*.csv"):
        shutil.copy(c, dst)
    open(f"{dst}/.unpacked", "w").close()
    print(f"[{(time.time() - T0) / 60:6.1f} min] unpacked {len(shards)} shards -> {dst}", flush=True)
    return dst


def setup():
    """Copy code to /tmp/code, point configs at the MGF manifests, return (code_dir, mgf_dir)."""
    global MGF
    ready = os.path.exists("/tmp/code/.setup_done")  # set up once; parallel GPU lanes then reuse it
    if not ready:
        code_init = glob.glob(f"{INPUT}/**/spectrafuse/__init__.py", recursive=True)[0]
        shutil.copytree(os.path.dirname(os.path.dirname(code_init)), "/tmp/code", dirs_exist_ok=True)
    os.chdir("/tmp/code")
    src = os.environ.get("SF_MGF")
    if not src:
        found = glob.glob(f"{INPUT}/**/test_DFF.csv", recursive=True)
        if not found:
            sh(f"find {INPUT} -maxdepth 5 | head -50", check=False)
            raise SystemExit("MGF manifests not found: is the spectrafuse-data output attached and saved?")
        src = os.path.dirname(found[0])
    mgf = MGF = unpack_mgf(src)
    if ready:
        return "/tmp/code", mgf
    for f in glob.glob("configs/*.yaml"):
        s = open(f).read()
        s = "\n".join(l for l in s.splitlines() if "test_DFDC.csv" not in l) + "\n"  # DFDC not used (closed)
        s = s.replace("/data/mgf", mgf).replace("workers: 8", f"workers: {WORKERS}")
        open(f, "w").write(s)
    if not os.environ.get("SF_NO_PIP"):
        sh("pip -q install open_clip_torch timm", check=False)
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv", check=False)
    os.makedirs(f"{WORK}/results/p1", exist_ok=True)
    open("/tmp/code/.setup_done", "w").close()
    return "/tmp/code", mgf


def keep_log(run_dir, tag, group="p1"):
    dst = f"{WORK}/runs/{group}/{tag}"
    os.makedirs(dst, exist_ok=True)
    for f in ("train_log.jsonl", "config.json"):
        if os.path.exists(f"{run_dir}/{f}"):
            shutil.copy(f"{run_dir}/{f}", dst)


def train_eval(tag, cfg, model=None, seed=0, extra="", robustness=True, keep_ckpt=False, attack=False, mgf=None,
               group="p1", bench="configs/mgf_bench.yaml"):
    """Train one model, evaluate it and keep the small result files. Skips work whose result already exists,
    and train.py resumes from last.pt, so re-running a job list after a disconnect continues where it stopped."""
    mgf = mgf or MGF
    run_dir = f"{RUNS}/{group}/{tag}_s{seed}"
    res = f"{WORK}/results/{group}/{tag}_s{seed}.json"
    adv = f"{WORK}/results/{group}/adv_{tag}_s{seed}.json"
    if os.path.exists(res) and (not attack or os.path.exists(adv)):
        print(f"=== {group}/{tag}: result exists, skipped", flush=True)
        return
    os.makedirs(os.path.dirname(res), exist_ok=True)
    if not os.path.exists(res):
        m = f"--model {model}" if model else ""
        sh(f"python train.py --config {cfg} {m} --seed {seed} --tag {tag} --set out_dir={RUNS}/{group} {extra} {EXTRA}")
        keep_log(run_dir, f"{tag}_s{seed}", group)
        rob = "--robustness DFF" if robustness else ""
        sh(f"python evaluate.py --ckpt {run_dir}/best.pt --bench {bench} --out {res} {rob} --workers {WORKERS}")
    if attack:
        sh(f"python attack_eval.py --ckpt {run_dir}/best.pt --manifest {mgf}/test_DFF.csv --out {adv}", check=False)
    if keep_ckpt:
        os.makedirs(f"{WORK}/ckpt", exist_ok=True)
        shutil.copy(f"{run_dir}/best.pt", f"{WORK}/ckpt/{tag}_s{seed}.pt")
    for f in ("last.pt", "best.pt"):  # free disk / Drive space once the results are written
        if os.path.exists(f"{run_dir}/{f}"):
            os.remove(f"{run_dir}/{f}")
    print(f"=== {group}/{tag} done at {(time.time() - T0) / 3600:.2f} h", flush=True)
