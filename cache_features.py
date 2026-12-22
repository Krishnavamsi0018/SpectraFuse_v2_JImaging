"""Cache the outputs of the two frozen streams of SpectraFuse-v2 (stage 2 then trains only the fusion head).

    python cache_features.py --train-manifest /tmp/mgf/p1_train.csv --bench configs/mgf_bench.yaml \
        --expert-ckpt /tmp/ckpt/spectrafuse_s0.pt --recon-root /tmp/recon --aes movq taef1 --views 2 --out /tmp/cache/p1

For the training split, `--views` passes over the real training faces are cached; every pass draws a fresh dataset
fake, SBI and SAS pseudo-fake and reconstruction pseudo-fake per real face, each with its own random training
degradation (exactly the stream TrainQuadDataset produces in successive epochs). Validation and test faces are cached
clean. Per split the folder holds cls.npy (N, 12, 1024), final.npy (N, 768), expert.npy (N, 512) as float16 and
meta.npz (label, type, video ids). CLIP runs on the first GPU, the expert on the second one if present.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from spectrafuse.data.datasets import EvalDataset, TrainStreamDataset, quad_collate, read_manifest
from spectrafuse.models import load_checkpoint
from spectrafuse.models.spectrafuse_v2 import CLIP_LAYERS, ClipMultiLayer
from spectrafuse.utils import load_yaml

T0 = time.time()


def log(m):
    print(f"[cache {(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


class Writer:
    def __init__(self, folder: Path, n: int, has_expert: bool):
        folder.mkdir(parents=True, exist_ok=True)
        mm = lambda name, shape: np.lib.format.open_memmap(folder / name, "w+", np.float16, shape)  # noqa: E731
        self.cls = mm("cls.npy", (n, len(CLIP_LAYERS), 1024))
        self.final = mm("final.npy", (n, 768))
        self.expert = mm("expert.npy", (n, 512)) if has_expert else None
        self.folder, self.n = folder, 0

    def add(self, s, e):
        k = s["cls"].shape[0]
        self.cls[self.n:self.n + k] = s["cls"].half().cpu().numpy()
        self.final[self.n:self.n + k] = s["final"].half().cpu().numpy()
        if self.expert is not None:
            self.expert[self.n:self.n + k] = e.half().cpu().numpy()
        self.n += k

    def close(self, **meta):
        for a in (self.cls, self.final, self.expert):
            if a is not None:
                a.flush()
        np.savez(self.folder / "meta.npz", n=self.n, **meta)


@torch.no_grad()
def encode(clip, expert, x, d0, d1):
    with torch.autocast("cuda", enabled=d0.type == "cuda"):
        s = clip(x.to(d0, non_blocking=True))
        e = None
        if expert is not None:
            with torch.autocast("cuda", enabled=d1.type == "cuda"):
                e = expert(x.to(d1, non_blocking=True))["embed"].float()
    return {"cls": s["cls"].float(), "final": s["final"].float()}, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-manifest", required=True); ap.add_argument("--bench", required=True)
    ap.add_argument("--expert-ckpt", default=None); ap.add_argument("--recon-root", default=None)
    ap.add_argument("--aes", nargs="*", default=[]); ap.add_argument("--views", type=int, default=2)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reals-per-batch", type=int, default=16); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget-min", type=float, default=1e9, help="stop caching further training views after this")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--skip-train", action="store_true")
    a = ap.parse_args()
    ng = torch.cuda.device_count()
    d0 = torch.device("cuda:0" if ng else "cpu"); d1 = torch.device(f"cuda:{min(1, ng - 1)}" if ng else "cpu")
    clip = ClipMultiLayer(pretrained=True).to(d0).eval()
    expert = None
    if a.expert_ckpt:
        expert, _ = load_checkpoint(a.expert_ckpt, d1); expert.eval()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    info = {"clip_layers": list(CLIP_LAYERS), "expert_ckpt": a.expert_ckpt, "aes": a.aes, "views": a.views, "seed": a.seed}

    # ---- training stream
    if not a.skip_train:
        rows = read_manifest(a.train_manifest, "train")
        recon = [f"{a.recon_root}/{ae}" for ae in a.aes] if a.recon_root else []
        ds = TrainStreamDataset(rows, 256, a.seed, recon_dirs=recon, use_sbi=True, use_sas=True)
        if a.limit:
            ds.real = ds.real[:a.limit]
        per = 4 + (1 if recon else 0)
        W = Writer(out / "train", a.views * len(ds) * per, expert is not None)
        labels, types, views = [], [], []
        over = lambda: (time.time() - T0) / 60 > a.budget_min  # noqa: E731
        for v in range(a.views):
            if over():
                break
            ds.set_epoch(v)
            dl = DataLoader(ds, batch_size=a.reals_per_batch, shuffle=False, num_workers=a.workers,
                            collate_fn=quad_collate, pin_memory=True, drop_last=False)
            for b, (x, y, t) in enumerate(dl):
                s, e = encode(clip, expert, x, d0, d1)
                W.add(s, e); labels.append(y.numpy()); types.append(t.numpy()); views.append(np.full(len(y), v))
                if b % 200 == 0:
                    log(f"train view {v}: {W.n} images")
                if over():
                    log(f"time budget reached during view {v}: {W.n} training images cached"); break
        W.close(label=np.concatenate(labels).astype(np.int8), type=np.concatenate(types).astype(np.int16),
                view=np.concatenate(views).astype(np.int8))
        info["n_train"] = W.n
        log(f"train cached: {W.n} images")

    # ---- validation (clean) and test sets (clean)
    sets = {"val": (a.train_manifest, "val")}
    sets.update({f"test_{k}": (v, "test") for k, v in load_yaml(a.bench)["test_sets"].items()})
    for name, (man, split) in sets.items():
        rows = read_manifest(man, split)
        if a.limit:
            rows = rows[:a.limit]
        W = Writer(out / name, len(rows), expert is not None)
        dl = DataLoader(EvalDataset(rows, 256), batch_size=64, num_workers=a.workers, pin_memory=True)
        for x, _, _ in dl:
            s, e = encode(clip, expert, x, d0, d1)
            W.add(s, e)
        W.close(label=np.array([r["label"] for r in rows], np.int8),
                video=np.array([r["dataset"] + "/" + r["video_id"] for r in rows]),
                method=np.array([r["method"] for r in rows]))
        info[f"n_{name}"] = W.n
        log(f"{name} cached: {W.n} images")
    json.dump(info, open(out / "info.json", "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
