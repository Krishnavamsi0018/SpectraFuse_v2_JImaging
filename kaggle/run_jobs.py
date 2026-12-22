"""Training/evaluation jobs for Kaggle kernels or Google Colab.

    python kaggle/run_jobs.py tf abl_core           # run groups (or single job ids) one after another
    python kaggle/run_lanes.py main tf abl_core     # same jobs, scheduled over all GPUs (see run_lanes.py)

Every job is one training run + its evaluation. A job whose result file exists is skipped, and train.py resumes
from last.pt, so any list can simply be re-run after a disconnect.

Groups (job ids in brackets)
    ours      SpectraFuse, P1, 20 epochs + robustness + white-box attacks            [p1:spectrafuse]
    cnn       EfficientNet-B4, Xception, ResNet-50, MesoInception-4 (P1)             [p1:<model>]
    main      ours + cnn
    tf        UnivFD, SBI, Swin-T, ViT-B/16 (P1)
    abl       ablations A0-A6, L1-L6 (seed 0); abl_core = 7 key variants, abl_rest = the other 6   [abl:<id>]
    logo      P2, leave one DFF generator out; logo_core = SpectraFuse + EfficientNet-B4,
              logo_rest = Xception, Swin-T, UnivFD, SBI                                [logo:<model>:<G>]
Ablations and P2 use SF_T2_EPOCHS epochs (default 20; the same value for every run within a table).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import setup, train_eval, sh, WORK  # noqa: E402

EP = int(os.environ.get("SF_T2_EPOCHS", "20"))
SF, BASE, SBI, TF = ("configs/spectrafuse_p1.yaml", "configs/baseline_p1.yaml", "configs/sbi_p1.yaml",
                     "configs/transformer_p1.yaml")
ABL = {
    "A0": "fusion=none use_sbi=false use_sas=false lam_con=0 lam_aux=0",
    "A1": "fusion=none use_sas=false lam_con=0 lam_aux=0",
    "A2": "fusion=none lam_con=0 lam_aux=0",
    "A3": "fusion=concat use_radial=false lam_con=0 lam_aux=0",
    "A4": "use_radial=false lam_con=0 lam_aux=0",
    "A5": "lam_con=0 lam_aux=0",
    "A6": "",
    "L1": "use_dct=false", "L2": "use_srm=false", "L3": "learnable_bands=false",
    "L4": "use_sas=false", "L5": "use_sbi=false", "L6": "fusion=add",
}
ABL_ORDER = ["A0", "A2", "A3", "A4", "A6", "L1", "L2", "A1", "A5", "L3", "L4", "L5", "L6"]  # key variants first
LOGO_M = {  # method: (config, model, extra, T4 hours per held-out generator at 10 epochs, from measured P1 runs)
    "spectrafuse": (SF, None, "", 2.5), "efficientnet_b4": (BASE, "efficientnet_b4", "", 1.0),
    "xception": (BASE, "xception", "", 1.0), "swin_t": (TF, "swin_t", "", 1.1),
    "univfd": (TF, "univfd", "lr_backbone=1e-3", 1.0), "sbi": (SBI, "efficientnet_b4", "", 1.2),
}


def _job(group, tag, cfg, est, model=None, extra="", robustness=False, attack=False, keep_ckpt=False,
         bench="configs/mgf_bench.yaml"):
    return dict(group=group, tag=tag, cfg=cfg, est=est, model=model, extra=extra, robustness=robustness,
                attack=attack, keep_ckpt=keep_ckpt, bench=bench)


def registry():
    """job id -> spec. est = single-T4 hours (training + evaluation), from the measured Kaggle P1 run; used only for scheduling."""
    J = {}
    J["p1:spectrafuse"] = _job("p1", "spectrafuse", SF, 5.5, extra="monitor_manifest={mgf}/test_WDF.csv",
                               robustness=True, attack=True, keep_ckpt=True)
    J["p1:efficientnet_b4"] = _job("p1", "efficientnet_b4", BASE, 2.0, "efficientnet_b4", robustness=True,
                                   attack=True, keep_ckpt=True)
    J["p1:xception"] = _job("p1", "xception", BASE, 1.9, "xception", robustness=True, attack=True)
    J["p1:resnet50"] = _job("p1", "resnet50", BASE, 1.7, "resnet50", robustness=True)
    J["p1:mesoinception4"] = _job("p1", "mesoinception4", BASE, 1.1, "mesoinception4")
    J["p1:univfd"] = _job("p1", "univfd", TF, 1.2, "univfd", "lr_backbone=1e-3 epochs=10", robustness=True,
                          attack=True)
    J["p1:sbi"] = _job("p1", "sbi", SBI, 2.5, robustness=True)
    J["p1:swin_t"] = _job("p1", "swin_t", TF, 2.2, "swin_t", robustness=True)
    J["p1:vit_b16"] = _job("p1", "vit_b16", TF, 2.3, "vit_b16")
    for a in ABL_ORDER:
        J[f"abl:{a}"] = _job("ablation", a, SF, 2.5 * EP / 10, extra=f"{ABL[a]} epochs={EP}")
    for m, (cfg, model, extra, est) in LOGO_M.items():
        ep = 10 if m == "univfd" else EP  # UnivFD trains only a linear probe (10 epochs, as in P1)
        for g in ("INS", "T2I", "INP"):
            man = "{mgf}/logo_train_wo" + g + ".csv"
            J[f"logo:{m}:{g}"] = _job("logo", f"{m}_{g}", cfg, est * (ep / 10 if m != "univfd" else 1), model,
                                      f"train_manifest={man} val_manifest={man} epochs={ep} {extra}",
                                      bench=f"configs/mgf_bench_logo_{g}.yaml")
    return J


JOBS = registry()
_P1 = lambda *ms: [f"p1:{m}" for m in ms]  # noqa: E731
_LOGO = lambda *ms: [f"logo:{m}:{g}" for m in ms for g in ("INS", "T2I", "INP")]  # noqa: E731
GROUPS = {
    "ours": _P1("spectrafuse"),
    "cnn": _P1("efficientnet_b4", "xception", "resnet50", "mesoinception4"),
    "tf": _P1("univfd", "sbi", "swin_t", "vit_b16"),
    "abl": [f"abl:{a}" for a in ABL_ORDER],
    "abl_core": [f"abl:{a}" for a in ABL_ORDER[:7]],
    "abl_rest": [f"abl:{a}" for a in ABL_ORDER[7:]],
    "logo": _LOGO(*LOGO_M),
    "logo_core": _LOGO("spectrafuse", "efficientnet_b4"),
    "logo_rest": _LOGO("xception", "swin_t", "univfd", "sbi"),
}
GROUPS["main"] = GROUPS["ours"] + GROUPS["cnn"]
GROUPS["p1"] = GROUPS["main"] + GROUPS["tf"]


def expand(names):
    out = []
    for n in names:
        if n in GROUPS:
            out += GROUPS[n]
        elif n in JOBS:
            out.append(n)
        else:
            raise SystemExit(f"unknown group/job {n!r}; groups: {list(GROUPS)}")
    return list(dict.fromkeys(out))  # keep order, drop duplicates


def result_paths(jid):
    j = JOBS[jid]
    base = f"{WORK}/results/{j['group']}"
    return [f"{base}/{j['tag']}_s0.json"] + ([f"{base}/adv_{j['tag']}_s0.json"] if j["attack"] else [])


def done(jid):
    return all(os.path.exists(p) for p in result_paths(jid))


def run(jid, mgf):
    j = JOBS[jid]
    train_eval(j["tag"], j["cfg"], model=j["model"], extra=j["extra"].replace("{mgf}", mgf),
               robustness=j["robustness"], keep_ckpt=j["keep_ckpt"], attack=j["attack"], group=j["group"],
               bench=j["bench"])


def labels():
    if not os.path.exists(f"{WORK}/results/p1/labels_DFF.npy"):
        sh(f"python tools/dump_labels.py --bench configs/mgf_bench.yaml --out {WORK}/results/p1")


if __name__ == "__main__":
    args = sys.argv[1:] or ["tf", "abl_core", "logo_core", "abl_rest", "logo_rest"]
    ids = [] if args == ["--setup-only"] else expand(args)
    _, mgf = setup()
    if args == ["--setup-only"]:
        raise SystemExit(0)
    labels()
    for jid in ids:
        print(f"##### job {jid}", flush=True)
        run(jid, mgf)
    print("##### all requested groups finished", flush=True)
