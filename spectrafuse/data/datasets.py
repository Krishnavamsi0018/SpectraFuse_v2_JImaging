"""Manifest-driven datasets for MGF-Bench.

A manifest is a CSV with columns
    path,label,dataset,method,family,split,video_id,identity,frame_idx,landmarks
label: 0 = real, 1 = fake; family in {real, FS, FR, FE, EFS, pseudo}; landmarks: optional .npy path.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .augment import degrade, random_train_degradation, self_blend, spectral_artifact_synthesis, face_mask

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# fine-grained type ids for the forgery-aware contrastive loss
TYPE_REAL, TYPE_SBI, TYPE_SAS = 0, 1, 2


def read_manifest(path: str | Path, split: str | None = None, root: str | Path | None = None) -> list[dict]:
    rows = []
    root = Path(root) if root else Path(path).parent
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if split and r.get("split") != split:
                continue
            r["label"] = int(r["label"])
            r["abspath"] = str((root / r["path"]).resolve()) if not Path(r["path"]).is_absolute() else r["path"]
            if r.get("landmarks") and not Path(r["landmarks"]).is_absolute():
                r["landmarks"] = str((root / r["landmarks"]).resolve())
            rows.append(r)
    return rows


def load_rgb(path: str, size: int) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if im.size != (size, size):
        im = im.resize((size, size), Image.BILINEAR)
    return np.asarray(im)


def to_tensor(img: np.ndarray) -> torch.Tensor:
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def load_landmarks(r: dict) -> np.ndarray | None:
    p = r.get("landmarks") or ""
    return np.load(p) if p and Path(p).exists() else None


class TrainQuadDataset(Dataset):
    """Each item = (real, fake, SBI(real), SAS(real)) with independent training degradations.

    Fakes are drawn class-balanced over manipulation methods so that rare methods are not swamped.
    """

    def __init__(self, rows: list[dict], size: int = 256, seed: int = 0,
                 use_sbi: bool = True, use_sas: bool = True, hflip: float = 0.5, use_dataset_fakes: bool = True):
        self.size, self.seed = size, seed
        self.real = [r for r in rows if r["label"] == 0]
        fakes = defaultdict(list)
        for r in rows:
            if r["label"] == 1:
                fakes[r["method"]].append(r)
        self.fake_methods = sorted(fakes)
        self.fakes = fakes
        # type ids: 0 real, 1 SBI, 2 SAS, 3.. dataset fake methods (incl. offline LDR pseudo-fakes)
        self.type_of = {m: 3 + i for i, m in enumerate(self.fake_methods)}
        self.use_sbi, self.use_sas, self.hflip = use_sbi, use_sas, hflip
        self.use_dataset_fakes = use_dataset_fakes  # False = SBI baseline (real faces + self-blended images only)
        self.epoch = 0
        if not self.real or (use_dataset_fakes and not self.fake_methods):
            raise ValueError("training manifest needs both real and fake rows")

    def set_epoch(self, e: int):
        self.epoch = e

    def __len__(self) -> int:
        return len(self.real)

    def _prep(self, img: np.ndarray, rng: np.random.Generator, flip: bool) -> torch.Tensor:
        img = random_train_degradation(img, rng)
        if flip:
            img = img[:, ::-1]
        return to_tensor(img)

    def __getitem__(self, i: int):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        r = self.real[i]
        real = load_rgb(r["abspath"], self.size)
        lm = load_landmarks(r)
        imgs, labels, types = [real], [0], [TYPE_REAL]
        if self.use_dataset_fakes:
            m = self.fake_methods[int(rng.integers(len(self.fake_methods)))]
            fr = self.fakes[m][int(rng.integers(len(self.fakes[m])))]
            imgs.append(load_rgb(fr["abspath"], self.size)); labels.append(1); types.append(self.type_of[m])
        if self.use_sbi:
            sbi, _ = self_blend(real, rng, lm)
            imgs.append(sbi); labels.append(1); types.append(TYPE_SBI)
        if self.use_sas:
            mask = face_mask(self.size, self.size, rng, lm)
            sas, _ = spectral_artifact_synthesis(real, rng, mask)
            imgs.append(sas); labels.append(1); types.append(TYPE_SAS)
        x = torch.stack([self._prep(im, rng, rng.random() < self.hflip) for im in imgs])
        return x, torch.tensor(labels, dtype=torch.float32), torch.tensor(types, dtype=torch.long)


def quad_collate(batch):
    x = torch.cat([b[0] for b in batch]); y = torch.cat([b[1] for b in batch]); t = torch.cat([b[2] for b in batch])
    return x, y, t


class EvalDataset(Dataset):
    """Evaluation frames, optionally under a fixed degradation (kind, level)."""

    def __init__(self, rows: list[dict], size: int = 256, degradation: tuple[str, float] | None = None, seed: int = 0):
        self.rows, self.size, self.deg, self.seed = rows, size, degradation, seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        img = load_rgb(r["abspath"], self.size)
        if self.deg is not None:
            img = degrade(img, self.deg[0], self.deg[1], np.random.default_rng((self.seed, i)))
        return to_tensor(img), r["label"], i


TYPE_LDR0 = 10  # decoder-reconstruction pseudo-fakes: type id 10 + index of the autoencoder


def recon_name(row: dict) -> str:
    """File name of the reconstruction of a real face (stable across the P1 and P2 manifests)."""
    import hashlib
    return hashlib.sha1(row["path"].encode()).hexdigest()[:20] + ".png"


class TrainStreamDataset(TrainQuadDataset):
    """The training stream of TrainQuadDataset (real, dataset fake, SBI, SAS, each with its own random training
    degradation) plus, optionally, a decoder-reconstruction (LDR) pseudo-fake of the same real face.

    recon_dirs: list of folders holding recon_name(row) reconstructions, one folder per autoencoder;
    per item one autoencoder is drawn at random. Used to cache the inputs of the frozen streams of SpectraFuse-v2.
    """

    def __init__(self, rows, size=256, seed=0, recon_dirs=(), **kw):
        super().__init__(rows, size, seed, **kw)
        self.recon_dirs = list(recon_dirs)

    def __getitem__(self, i: int):
        x, y, t = super().__getitem__(i)
        if not self.recon_dirs:
            return x, y, t
        rng = np.random.default_rng((self.seed, self.epoch, i, 7))
        k = int(rng.integers(len(self.recon_dirs)))
        img = load_rgb(f"{self.recon_dirs[k]}/{recon_name(self.real[i])}", self.size)
        xr = self._prep(img, rng, rng.random() < self.hflip).unsqueeze(0)
        return (torch.cat([x, xr]), torch.cat([y, torch.ones(1)]),
                torch.cat([t, torch.tensor([TYPE_LDR0 + k], dtype=torch.long)]))
