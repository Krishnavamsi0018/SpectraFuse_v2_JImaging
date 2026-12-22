"""SpectraFuse-v2 session (Kaggle 'GPU T4 x2'): decoder reconstructions -> stream cache -> fusion heads.

    python kaggle/run_v2.py pilot            # P1: cache + all pre-registered head variants (+ pixel-level check)
    python kaggle/run_v2.py confirm          # P1 again with an independent cache draw (seed 1) and 3 head seeds
    python kaggle/run_v2.py final            # final detector (ml_ssl + clip_lin_ssl heads): checkpoints, pixel-level
                                             #   evaluation with robustness, white-box attacks, degradation diagnostic
    python kaggle/run_v2.py logo             # P2: leave one generator out (INS, T2I, INP), heads x 3 seeds

Every head variant that is trained is reported (results/v2/<tag>_s0.json); nothing is selected on test data.
Budget SF_BUDGET_H (hours); no new step is started when it would not fit.
"""
import glob
import os
import shutil
import subprocess
import sys
import tarfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

T0 = time.time()
BUDGET = float(os.environ.get("SF_BUDGET_H", "2.2")) * 3600
try:
    import torch
    NG = max(1, torch.cuda.device_count())
except Exception:
    NG = 1
WORK = common.WORK
PY = sys.executable

# pre-registered head variants (tag, arguments); "v2" is the full method
VARIANTS = [
    ("clip_lin", "--mode final"),                                              # UnivFD reproduction on the cache
    ("v2", "--mode layers --expert --pseudo sbi sas ldr"),                    # full SpectraFuse-v2
    ("ml_ssl", "--mode layers --pseudo sbi sas ldr"),                         # without the forensic expert
    ("ml", "--mode layers"),                                                  # multi-layer CLIP only
    ("clip_lin_ssl", "--mode final --pseudo sbi sas ldr"),                    # linear probe + pseudo-fakes
    ("ml_ss", "--mode layers --pseudo sbi sas"),                              # without reconstruction pseudo-fakes
    ("v2_noldr", "--mode layers --expert --pseudo sbi sas"),
    ("v2_nodrop", "--mode layers --expert --pseudo sbi sas ldr --drop-expert 0"),
    ("v2_nocon", "--mode layers --expert --pseudo sbi sas ldr --lam-con 0"),
]

# confirmation run (registered 2026-12-08 after the pilot, before any of these results existed): every variant
# below is trained with head seeds 0,1,2 on a cache with fresh pseudo-fake/degradation draws (cache seed 1)
CONFIRM = [
    ("ml_ssl", "--mode layers --pseudo sbi sas ldr"),
    ("mlf_ssl", "--mode layers --final-token --pseudo sbi sas ldr"),   # new: final embedding as an extra token
    ("clip_lin_ssl", "--mode final --pseudo sbi sas ldr"),
    ("v2", "--mode layers --expert --pseudo sbi sas ldr"),
    ("clip_lin", "--mode final"),
    ("ml_ss", "--mode layers --pseudo sbi sas"),
    ("ml", "--mode layers"),
    ("mlf", "--mode layers --final-token"),
]
HEAD_SEEDS = (0, 1, 2)

# final SpectraFuse-v2 detector (decided 2026-12-08 after the pilot + confirmation runs, disclosed in the paper):
# probability average of the layer-token head and the final-embedding head, both trained with SBI/SAS/LDR
MEMBERS = [("ml_ssl", "--mode layers --pseudo sbi sas ldr"), ("clip_lin_ssl", "--mode final --pseudo sbi sas ldr")]
# P2 heads: the two members, the in-pipeline UnivFD probe and two ablations (no expert: it saw every generator)
LOGO_HEADS = MEMBERS + [("clip_lin", "--mode final"), ("ml_ss", "--mode layers --pseudo sbi sas"),
                        ("ml", "--mode layers")]
LOGO_G = ("INS", "T2I", "INP")


def log(m):
    print(f"[v2 {(time.time() - T0) / 3600:5.2f} h] {m}", flush=True)


def left_h():
    return (BUDGET - (time.time() - T0)) / 3600


def sh(cmd, env=None):
    log("+ " + cmd)
    return subprocess.run(cmd, shell=True, env={**os.environ, **(env or {})}).returncode


def expert_ckpt():
    dst = "/tmp/ckpt/spectrafuse_s0.pt"
    if not os.path.exists(dst):
        for t in glob.glob(f"{common.INPUT}/**/session_out.tar", recursive=True):
            with tarfile.open(t) as tf:
                names = tf.getnames()
                if "ckpt/spectrafuse_s0.pt" in names:
                    tf.extract("ckpt/spectrafuse_s0.pt", "/tmp", filter="data"); break
    assert os.path.exists(dst), "expert checkpoint ckpt/spectrafuse_s0.pt not found in the attached outputs"
    return dst


def recon_all(man):
    # 1) reconstruction pseudo-fakes, one autoencoder per GPU
    ng = NG
    if ng >= 2:
        ps = [subprocess.Popen(f"{PY} tools/make_recon.py --manifest {man} --out /tmp/recon --ae {ae} --device cuda:{g} "
                               f"--splits train", shell=True) for g, ae in enumerate(["movq", "taef1"])]
        codes = [p.wait() for p in ps]
    else:
        codes = [sh(f"{PY} tools/make_recon.py --manifest {man} --out /tmp/recon --ae {ae} --device cuda:0 --splits train")
                 for ae in ["movq", "taef1"]]
    aes = [ae for ae, c in zip(["movq", "taef1"], codes) if c == 0]
    log(f"reconstructions done: {aes} (exit codes {codes})")
    return aes


def run_heads(cache, out, jobs, exp, save_v2=False, save_tags=()):
    """jobs: list of (tag, args, seed); one job per GPU at a time."""
    queue = list(jobs); running = {}
    while queue or running:
        for g in range(NG):
            if g not in running and queue and left_h() > 0.25:
                tag, args, seed = queue.pop(0)
                ck = (f"--save-ckpt {WORK}/ckpt/spectrafuse_v2_s0.pt --expert-ckpt {exp}"
                      if save_v2 and tag == "v2" and seed == 0 else "")
                if tag in save_tags:
                    ck = f"--save-ckpt {WORK}/ckpt/head_{tag}_s{seed}.pt"
                lg = f"{WORK}/logs/head_{os.path.basename(out)}_{tag}_s{seed}.log"
                cmd = (f"{PY} train_head.py --cache {cache} --tag {tag} --seed {seed} --out-dir {out} {args} {ck} "
                       f"> {lg} 2>&1")
                log(f"gpu{g} <- {tag} s{seed}")
                running[g] = (tag, seed, lg, subprocess.Popen(cmd, shell=True,
                                                              env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}))
        for g, (tag, seed, lg, p) in list(running.items()):
            if p.poll() is not None:
                tail = (open(lg).read().strip().splitlines() or [""])[-1][:300]
                log(f"gpu{g} finished {tag} s{seed} (exit {p.returncode}): {tail}")
                del running[g]
        if left_h() <= 0.25:
            queue = []
        time.sleep(10)


def pilot(mgf):
    exp = expert_ckpt()
    sh("pip -q install diffusers accelerate", None)
    man = f"{mgf}/p1_train.csv"
    aes = recon_all(man)
    global VARIANTS
    if not aes:  # never report a variant as using reconstructions when there are none
        log("WARNING: no reconstruction pseudo-fakes available; variants that need them are skipped")
        VARIANTS = [v for v in VARIANTS if "ldr" not in v[1]]
    # 2) stream cache (training views stop early if the budget gets tight)
    cache = "/tmp/cache/p1"
    budget_min = max(20, (left_h() - 0.9) * 60)
    sh(f"{PY} cache_features.py --train-manifest {man} --bench configs/mgf_bench.yaml --expert-ckpt {exp} "
       f"--recon-root /tmp/recon --aes {' '.join(aes)} --views 2 --out {cache} --workers {common.WORKERS} "
       f"--budget-min {budget_min:.0f}")
    shutil.copy(f"{cache}/info.json", f"{WORK}/results/v2/cache_info.json")
    # 3) head variants on two GPUs
    out = f"{WORK}/results/v2"
    run_heads(cache, out, [(t, a, 0) for t, a in VARIANTS], exp, save_v2=True)
    # 4) pixel-level check of the full model (same scores as the cache, end-to-end through CLIP + expert + head)
    if os.path.exists(f"{WORK}/ckpt/spectrafuse_v2_s0.pt") and left_h() > 0.3:
        sh(f"{PY} evaluate.py --ckpt {WORK}/ckpt/spectrafuse_v2_s0.pt --bench configs/mgf_bench.yaml "
           f"--out {WORK}/results/v2_pixel/spectrafuse_v2_s0.json --workers {common.WORKERS}")


def confirm(mgf):
    exp = expert_ckpt()
    sh("pip -q install diffusers accelerate", None)
    man = f"{mgf}/p1_train.csv"
    aes = recon_all(man)
    jobs = [(t, a, sd) for sd in HEAD_SEEDS for t, a in CONFIRM]  # seed-major: every variant gets seed 0 first
    if not aes:
        log("WARNING: no reconstruction pseudo-fakes available; variants that need them are skipped")
        jobs = [j for j in jobs if "ldr" not in j[1]]
    cache = "/tmp/cache/p1c1"
    budget_min = max(20, (left_h() - 0.6) * 60)
    sh(f"{PY} cache_features.py --train-manifest {man} --bench configs/mgf_bench.yaml --expert-ckpt {exp} "
       f"--recon-root /tmp/recon --aes {' '.join(aes)} --views 2 --seed 1 --out {cache} --workers {common.WORKERS} "
       f"--budget-min {budget_min:.0f}")
    out = f"{WORK}/results/v2_confirm"
    shutil.copy(f"{cache}/info.json", f"{out}/cache_info.json")
    run_heads(cache, out, jobs, exp)


def ensemble(cache, out, seeds):
    for sd in seeds:
        if all(os.path.exists(f"{out}/{t}_s{sd}.scores.npz") for t, _ in MEMBERS):
            sh(f"{PY} tools/ensemble_results.py --cache {cache} --res-dir {out} --seed {sd} --name sfv2 "
               f"--tags {' '.join(t for t, _ in MEMBERS)}")


def build_cache(man, bench, aes, out, seed, budget_min):
    return sh(f"{PY} cache_features.py --train-manifest {man} --bench {bench} --recon-root /tmp/recon "
              f"--aes {' '.join(aes)} --views 2 --seed {seed} --out {out} --workers {common.WORKERS} "
              f"--budget-min {budget_min:.0f}")


def final(mgf):
    """Final detector on P1: heads on the seed-0 cache (= the pilot cache), merged pixel-level checkpoint, then
    evaluate.py (+ robustness on DFF), white-box FGSM/PGD and the degradation diagnostic, both GPUs in parallel."""
    sh("pip -q install diffusers accelerate", None)
    man = f"{mgf}/p1_train.csv"
    aes = recon_all(man)
    assert aes, "no reconstruction pseudo-fakes: the final detector needs them"
    cache = "/tmp/cache/p1"
    build_cache(man, "configs/mgf_bench.yaml", aes, cache, 0, max(20, (left_h() - 1.6) * 60))
    out = f"{WORK}/results/v2_final"
    os.makedirs(out, exist_ok=True); shutil.copy(f"{cache}/info.json", f"{out}/cache_info.json")
    run_heads(cache, out, [(t, a, sd) for sd in HEAD_SEEDS for t, a in MEMBERS], None,
              save_tags=[t for t, _ in MEMBERS])
    ensemble(cache, out, HEAD_SEEDS)
    ck = f"{WORK}/ckpt/sfv2_s0.pt"
    sh(f"{PY} tools/make_ensemble_ckpt.py --ckpts " + " ".join(f"{WORK}/ckpt/head_{t}_s0.pt" for t, _ in MEMBERS)
       + f" --out {ck}")
    os.makedirs(f"{WORK}/results/p1", exist_ok=True)
    g1 = {**os.environ, "CUDA_VISIBLE_DEVICES": str(min(1, NG - 1))}
    log("gpu0: evaluate.py (+ robustness) | gpu1: attacks, then degradation diagnostic")
    p_att = subprocess.Popen(
        f"{PY} attack_eval.py --ckpt {ck} --manifest {mgf}/test_DFF.csv --out {WORK}/results/p1/adv_sfv2_s0.json "
        f"> {WORK}/logs/attack_sfv2.log 2>&1 && {PY} tools/degradation_diag.py --manifest {mgf}/test_DFF.csv "
        f"--ckpt sfv2={ck} --out {WORK}/results/p1/diag_sfv2.json > {WORK}/logs/diag_sfv2.log 2>&1",
        shell=True, env=g1)
    sh(f"{PY} evaluate.py --ckpt {ck} --bench configs/mgf_bench.yaml --out {WORK}/results/p1/sfv2_s0.json "
       f"--robustness DFF --workers {common.WORKERS}", {"CUDA_VISIBLE_DEVICES": "0"})
    log(f"attacks + diagnostic exit {p_att.wait()}")


def logo(mgf):
    """P2: for each held-out generator G a cache of logo_train_wo<G> (+ its held-out test set), the P2 heads with
    3 seeds and the detector (member average). The reconstructions of the real faces are shared."""
    sh("pip -q install diffusers accelerate", None)
    aes = None
    for g in LOGO_G:
        aes = recon_all(f"{mgf}/logo_train_wo{g}.csv")  # real faces already reconstructed are skipped
    assert aes, "no reconstruction pseudo-fakes"
    for i, g in enumerate(LOGO_G):
        out = f"{WORK}/results/v2_logo/{g}"; os.makedirs(out, exist_ok=True)
        cache = f"/tmp/cache/logo_{g}"
        per_g = (left_h() - 0.35 * (len(LOGO_G) - i)) / (len(LOGO_G) - i)  # leave time for the heads
        build_cache(f"{mgf}/logo_train_wo{g}.csv", f"configs/mgf_bench_logo_{g}.yaml", aes, cache, 0,
                    max(15, per_g * 60))
        shutil.copy(f"{cache}/info.json", f"{out}/cache_info.json")
        run_heads(cache, out, [(t, a, sd) for sd in HEAD_SEEDS for t, a in LOGO_HEADS], None)
        ensemble(cache, out, HEAD_SEEDS)
        shutil.rmtree(cache, ignore_errors=True)


def watchdog():
    """End the session cleanly shortly after the budget, whatever is still running (keeps the saved outputs)."""
    import threading

    def stop():
        log("watchdog: budget exhausted, stopping all jobs")
        os.system("pkill -f make_recon.py; pkill -f cache_features.py; pkill -f train_head.py; pkill -f evaluate.py")
        time.sleep(5)
        os._exit(0)
    t = threading.Timer(BUDGET + 600, stop); t.daemon = True; t.start()


def main():
    watchdog()
    log(f"{NG} GPU(s), budget {BUDGET / 3600:.1f} h")
    _, mgf = common.setup()
    os.chdir("/tmp/code")
    for d in ("results/v2", "results/v2_pixel", "results/v2_confirm", "ckpt", "logs"):
        os.makedirs(f"{WORK}/{d}", exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    if what == "pilot":
        pilot(mgf)
    elif what == "confirm":
        confirm(mgf)
    elif what == "final":
        final(mgf)
    elif what == "logo":
        logo(mgf)
    log("session finished")


if __name__ == "__main__":
    main()
