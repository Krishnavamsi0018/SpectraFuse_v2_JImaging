"""Train SpectraFuse or a baseline on an MGF-Bench protocol.

    python train.py --config configs/spectrafuse_p1.yaml --seed 0
    python train.py --config configs/baseline.yaml --model xception --seed 0
    python train.py --config configs/spectrafuse_p1.yaml --set fusion=concat --tag abl_concat   # ablation
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from spectrafuse.data.datasets import EvalDataset, TrainQuadDataset, quad_collate, read_manifest
from spectrafuse.losses import spectrafuse_loss
from spectrafuse.metrics import binary_metrics
from spectrafuse.models import build_model
from spectrafuse.utils import load_yaml, parse_value

from spectrafuse.models import SF_KEYS as MODEL_KEYS  # noqa: E402  (kept for older scripts)


def load_cfg(path: str, overrides: list[str]) -> dict:
    cfg = load_yaml(path)
    for kv in overrides:
        k, v = kv.split("=", 1)
        cfg[k] = parse_value(v)
    return cfg


def seed_all(s: int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True  # fixed 256x256 inputs: let cuDNN pick the fastest kernels


@torch.no_grad()
def predict(model, rows, size, device, bs=64, workers=4, degradation=None):
    model.eval()
    dl = DataLoader(EvalDataset(rows, size, degradation), batch_size=bs, num_workers=workers)
    probs = np.zeros(len(rows), np.float32)
    for x, _, idx in dl:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logit = model(x.to(device, non_blocking=True))["logit"]
        probs[idx.numpy()] = torch.sigmoid(logit.float()).cpu().numpy()
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="override config entries, e.g. fusion=concat")
    a = ap.parse_args()
    cfg = load_cfg(a.config, a.set)
    if a.model:
        cfg["model"] = a.model
    seed_all(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = a.tag or cfg["model"]
    out_dir = Path(cfg["out_dir"]) / f"{tag}_s{a.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(out_dir / "config.json", "w"), indent=2)

    train_rows = read_manifest(cfg["train_manifest"], "train")
    k = cfg.get("train_frames_per_video")  # optional compute budget: keep k evenly spaced frames per video
    if k:
        from collections import defaultdict
        byv = defaultdict(list)
        for r in train_rows:
            byv[(r["dataset"], r["method"], r["video_id"])].append(r)
        train_rows = []
        for v in byv.values():
            v.sort(key=lambda r: int(r.get("frame_idx") or 0))
            idx = np.linspace(0, len(v) - 1, num=min(k, len(v))).round().astype(int)
            train_rows += [v[i] for i in sorted(set(idx))]
    val_rows = read_manifest(cfg["val_manifest"], "val")
    is_sf = cfg["model"] == "spectrafuse"
    ds = TrainQuadDataset(train_rows, cfg["img_size"], a.seed,
                          use_sbi=cfg.get("use_sbi", is_sf), use_sas=cfg.get("use_sas", is_sf),
                          use_dataset_fakes=cfg.get("use_dataset_fakes", True))
    dl = DataLoader(ds, batch_size=cfg["reals_per_batch"], shuffle=True, num_workers=cfg["workers"],
                    collate_fn=quad_collate, drop_last=True, pin_memory=True, persistent_workers=cfg["workers"] > 0)

    mk = {k: v for k, v in cfg.items() if k in MODEL_KEYS} if is_sf else {}
    model = build_model(cfg["model"], pretrained=cfg.get("pretrained", True), **mk).to(device)
    if is_sf:
        groups = model.param_groups(cfg["lr_backbone"], cfg["lr_new"], cfg["weight_decay"])
    else:
        groups = [{"params": model.parameters(), "lr": cfg["lr_backbone"], "weight_decay": cfg["weight_decay"]}]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999))
    base_lrs = [g["lr"] for g in opt.param_groups]
    steps_per_epoch = len(dl)
    total, warm = cfg["epochs"] * steps_per_epoch, cfg["warmup_epochs"] * steps_per_epoch
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best, step, start = -1.0, 0, 0
    ck_path = out_dir / "last.pt"
    if ck_path.exists():  # resume (e.g. after a Kaggle/Colab session limit)
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"], ck.get("best", -1.0)
        step = start * steps_per_epoch
        print(f"resumed from epoch {start} (best val AUC {best:.4f})")
    log = open(out_dir / "train_log.jsonl", "a")
    for epoch in range(start, cfg["epochs"]):
        ds.set_epoch(epoch)
        model.train()
        t0, run = time.time(), {"total": 0.0, "cls": 0.0, "aux": 0.0, "con": 0.0}
        for x, y, t in dl:
            # cosine schedule with linear warm-up
            f = step / max(1, warm) if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * f
            x, y, t = x.to(device, non_blocking=True), y.to(device), t.to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(x)
            L = spectrafuse_loss(out, y, t, cfg["lam_aux"] if is_sf else 0.0, cfg["lam_con"] if is_sf else 0.0,
                                 cfg["tau"], cfg["label_smoothing"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(L["total"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt); scaler.update()
            for k in run:
                run[k] += float(L[k]) if k in L else 0.0
            step += 1
        probs = predict(model, val_rows, cfg["img_size"], device, workers=cfg["workers"])
        val = binary_metrics(np.array([r["label"] for r in val_rows]), probs)
        rec = {"epoch": epoch + 1, **{f"train_{k}": v / steps_per_epoch for k, v in run.items()},
               "val_auc": val.get("auc"), "val_acc": val["acc"], "time_s": time.time() - t0}
        if cfg.get("monitor_manifest"):  # optional unseen-domain monitor (never used for model selection)
            mrows = read_manifest(cfg["monitor_manifest"], "test")
            mp = predict(model, mrows, cfg["img_size"], device, workers=cfg["workers"])
            rec["monitor_auc"] = binary_metrics(np.array([r["label"] for r in mrows]), mp).get("auc")
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps(rec))
        if (val.get("auc") or 0) > best:  # model selection on the in-domain validation split only
            best = val["auc"]
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch + 1}, out_dir / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "cfg": cfg, "epoch": epoch + 1, "best": best}, ck_path)


if __name__ == "__main__":
    main()
