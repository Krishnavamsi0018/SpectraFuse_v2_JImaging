"""Build notebooks/spectrafuse_colab.ipynb: a single self-contained Colab notebook (the code is embedded),
so nothing else has to be uploaded.   python tools/build_colab_notebook.py"""
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"__pycache__", "notebooks", ".pytest_cache", "runs", "results"}

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if p.is_file() and not (set(rel.parts) & SKIP) and p.suffix in {".py", ".yaml", ".txt", ".sh", ".md"}:
            z.write(p, Path("code") / rel)
b64 = base64.b64encode(buf.getvalue()).decode()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip().splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip().splitlines(True)}


cells = [
    md("""
# SpectraFuse experiments on Google Colab

1. **Runtime → Change runtime type →** choose **A100 GPU** (else the fastest offered: H100 / A100 / L4 / T4) → Save.
2. Check `JOBS` in the first code cell (which experiment groups this notebook runs).
3. **Runtime → Run all.** Allow Google Drive access when asked (results are saved to *My Drive/spectrafuse*).
4. Keep this tab open until the last cell prints **all requested groups finished**.
   If Colab disconnects, simply **Run all** again: finished jobs are skipped and training resumes from the last epoch.
5. At the end, download the folder **My Drive/spectrafuse/results** (and **runs**) — a few MB — and send it back.

| Group | What it trains |
|---|---|
| `tf` | SBI, ViT-B/16, Swin-T, UnivFD baselines (main comparison) |
| `abl_core`, `abl_rest` | 13 ablation variants of SpectraFuse (7 key ones first) |
| `logo_core`, `logo_rest` | leave-one-generator-out: SpectraFuse + EfficientNet-B4 first, then 4 more detectors |
| `ours`, `cnn` | SpectraFuse and the CNN baselines (normally run on Kaggle) |
"""),
    code("""
JOBS = "__JOBS__"   # experiment groups, run in this order
TIER2_EPOCHS = __EP__        # epochs for the ablation and leave-one-generator-out runs
DRIVE_FOLDER = "spectrafuse"
"""),
    code("""
import os, subprocess
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True,
                     capture_output=True, text=True).stdout or "NO GPU - choose a GPU runtime first!")
from google.colab import drive
drive.mount("/content/drive")
D = f"/content/drive/MyDrive/{DRIVE_FOLDER}"
os.makedirs(D, exist_ok=True)
print("results will be saved to", D)
"""),
    code("CODE_ZIP_B64 = " + json.dumps(b64) + """
import base64, io, zipfile, shutil
shutil.rmtree("/content/src", ignore_errors=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_ZIP_B64))).extractall("/content/src")
print("code unpacked to /content/src/code")
"""),
    code("""
os.environ.update(SF_INPUT="/content/src", SF_WORK=D, SF_RUNS=f"{D}/ckpt_tmp",
                  SF_SHARDS=f"{D}/mgf_shards", SF_MGF=f"{D}/mgf_shards", SF_T2_EPOCHS=str(TIER2_EPOCHS))
!pip -q install facexlib face-alignment huggingface_hub open_clip_torch timm
"""),
    md("**Data** (first run only, ~2–4 h): downloads DeepFakeFace + WildDeepfake (test) from Hugging Face, "
       "crops the faces and stores them on your Drive (~9 GB). Later runs skip this step."),
    code("!cd /content/src/code && python kaggle/run_data.py"),
    md("**Training and evaluation** (many hours). Re-run after a disconnect to continue."),
    code("!cd /content/src/code && python kaggle/run_jobs.py {JOBS}"),
    code("""
import glob
fs = sorted(glob.glob(f"{D}/results/**/*.json", recursive=True))
print(len(fs), "result files:"); print("\\n".join(f.replace(D + "/", "  ") for f in fs))
print("\\nDownload My Drive/" + DRIVE_FOLDER + "/results and /runs and send them back.")
"""),
    md("**Stop paying:** the next cell releases the GPU, so no more compute units are used (results are safe on Drive)."),
    code("""
from google.colab import runtime
runtime.unassign()
"""),
]
VARIANTS = {  # file suffix: (JOBS, epochs for ablations / P2, who runs it)
    "": ("tf abl_core logo_core abl_rest logo_rest", 20, "one fast GPU runs everything"),
    "_ME": ("tf logo_core", 10,
            "Colab #1 - transformer baselines + leave-one-generator-out (SpectraFuse, EfficientNet-B4)"),
    "_ME2": ("abl_core abl_rest", 10, "Colab #2 (second tab, same account) - the 13 ablation variants of "
             "SpectraFuse; it waits for the data built by the first tab"),
}
for suf, (jobs, ep, who) in VARIANTS.items():
    cs = [dict(c, source=[l.replace("__JOBS__", jobs).replace("__EP__", str(ep)) for l in c["source"]])
          for c in cells]
    note = f"**This copy: {who}.** Keep `JOBS` as it is." + chr(10)
    cs[0] = dict(cs[0], source=[note, chr(10)] + cs[0]["source"])
    nb = {"cells": cs, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                    "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 0}
    out = ROOT / "notebooks" / f"spectrafuse_colab{suf}.ipynb"
    json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
    print(f"wrote {out.name} ({out.stat().st_size / 1024:.0f} KB): JOBS='{jobs}', epochs={ep}")
