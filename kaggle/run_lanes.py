"""Schedule jobs over all GPUs of one session (Kaggle 'GPU T4 x2', or a single Colab GPU).

    python kaggle/run_lanes.py main tf abl_core

* Jobs are handed out in the given (priority) order to whichever GPU becomes free, so no GPU idles.
* Session budget SF_BUDGET_H hours (default 11.3, Kaggle stops sessions at 12 h): a job is started only if its
  estimated time still fits; shortly before the budget runs out, running jobs are stopped and the script exits
  normally, so every finished result is kept in the saved output.
* Results already present (also in the outputs of earlier sessions attached as inputs) are not recomputed.
* Actual job times are written to results/timings.json to refine the estimates.
"""
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import run_jobs as R  # noqa: E402

T0 = time.time()
BUDGET = float(os.environ.get("SF_BUDGET_H", "11.3")) * 3600
SAFETY = float(os.environ.get("SF_EST_FACTOR", "1.1"))
MIN_PARTIAL = float(os.environ.get("SF_MIN_PARTIAL_H", "0.75"))  # start a job that cannot finish only if this much is left
HERE = os.path.abspath(__file__)
RJ = os.path.join(os.path.dirname(HERE), "run_jobs.py")


def log(msg):
    print(f"[sched {(time.time() - T0) / 3600:5.2f} h] {msg}", flush=True)


TOPS = ("results", "runs", "ckpt", "runs_tmp")  # runs_tmp: last.pt of jobs stopped by the time limit


def carry_previous_results():
    """Bring the outputs of earlier sessions (attached kernel outputs, packed or loose) into this session."""
    import tarfile
    n = 0
    for t in glob.glob(f"{common.INPUT}/**/session_out.tar", recursive=True):
        with tarfile.open(t) as tf:
            for m in tf.getmembers():
                if m.isfile() and not os.path.exists(os.path.join(common.WORK, m.name)):
                    tf.extract(m, common.WORK, filter="data"); n += 1
    for top in TOPS:
        for src in glob.glob(f"{common.INPUT}/**/{top}", recursive=True):
            if os.path.abspath(src).startswith(os.path.abspath(common.WORK)) or "/code/" in src.replace("\\", "/"):
                continue
            for f in glob.glob(f"{src}/**/*", recursive=True):
                if os.path.isfile(f):
                    dst = os.path.join(common.WORK, top, os.path.relpath(f, src))
                    if not os.path.exists(dst):
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        shutil.copy(f, dst); n += 1
    if n:
        log(f"carried over {n} files from earlier sessions")


def n_gpus():
    if os.environ.get("SF_NGPU"):
        return int(os.environ["SF_NGPU"])
    try:
        import torch
        return max(1, torch.cuda.device_count())
    except Exception:
        return 1


def main():
    names = sys.argv[1:] or ["main", "tf", "abl_core"]
    queue = R.expand(names)
    subprocess.check_call([sys.executable, RJ, "--setup-only"])  # copy code, unpack data, patch configs once
    os.chdir("/tmp/code")
    carry_previous_results()
    R.labels()
    queue = [j for j in queue if not R.done(j)]
    log(f"{len(queue)} jobs to do on {n_gpus()} GPU(s): {queue}")
    tpath = f"{common.WORK}/results/timings.json"
    timings = json.load(open(tpath)) if os.path.exists(tpath) else {}
    free, running = list(range(n_gpus())), {}  # gpu -> (job, proc, t_start)
    while queue or running:
        left = BUDGET - (time.time() - T0)
        # hand out work: first job (priority order) whose estimate still fits the remaining budget
        while free and queue:
            fit = [j for j in queue if R.JOBS[j]["est"] * 3600 * SAFETY < left]
            if not fit and left > MIN_PARTIAL * 3600:
                # nothing finishes in time: start the next job anyway; train.py saves last.pt every epoch and the
                # next session (this output attached) resumes it, so the remaining GPU time is not left idle
                fit = queue[:1]
                log(f"{fit[0]} will not finish in the {left / 3600:.2f} h left: starting it to continue next session")
            if not fit:
                log(f"only {left / 3600:.2f} h left; not starting: {queue}")
                queue = []
                break
            j, g = fit[0], free.pop(0)
            queue.remove(j)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}
            p = subprocess.Popen([sys.executable, RJ, j], env=env, start_new_session=True)
            running[g] = (j, p, time.time())
            log(f"gpu{g} <- {j} (est {R.JOBS[j]['est']:.1f} h)")
        for g, (j, p, ts) in list(running.items()):
            if p.poll() is not None:
                dt = (time.time() - ts) / 3600
                ok = p.returncode == 0 and R.done(j)
                log(f"gpu{g} finished {j} in {dt:.2f} h ({'ok' if ok else 'FAILED, code %s' % p.returncode})")
                timings[j] = {"hours": round(dt, 3), "ok": ok, "gpu": os.environ.get("SF_GPU_NAME", "")}
                os.makedirs(os.path.dirname(tpath), exist_ok=True)
                json.dump(timings, open(tpath, "w"), indent=1)
                del running[g]; free.append(g)
        if time.time() - T0 > BUDGET + 900:  # hard stop 15 min after the budget: keep the session's output
            for g, (j, p, ts) in running.items():
                log(f"time budget exhausted: stopping {j} on gpu{g} (its last.pt is kept for a later session if SF_RUNS is in the output)")
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except Exception:
                    p.terminate()
            time.sleep(30)
            break
        time.sleep(20)
    pending = [j for j in R.expand(names) if not R.done(j)]
    log(f"session finished; still to do: {pending if pending else 'nothing'}")
    open(f"{common.WORK}/results/pending.txt", "w").write("\n".join(pending))
    if os.environ.get("SF_PACK_OUTPUT"):  # Kaggle: save one archive instead of hundreds of loose files
        import tarfile
        out = f"{common.WORK}/session_out.tar"
        with tarfile.open(out + ".part", "w") as tf:
            for top in TOPS:
                if os.path.isdir(f"{common.WORK}/{top}"):
                    tf.add(f"{common.WORK}/{top}", arcname=top)
        os.replace(out + ".part", out)
        for top in TOPS:
            shutil.rmtree(f"{common.WORK}/{top}", ignore_errors=True)
        log(f"packed outputs -> {out} ({os.path.getsize(out) / 2**20:.0f} MB)")


if __name__ == "__main__":
    main()
