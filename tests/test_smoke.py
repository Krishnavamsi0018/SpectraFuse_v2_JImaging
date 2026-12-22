"""Smoke tests: shapes, gradients, ablation switches, augmentations and metrics.

    python -m pytest -q tests        (or)        python tests/test_smoke.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from spectrafuse.data.augment import DEGRADATION_LEVELS, degrade, self_blend, spectral_artifact_synthesis  # noqa: E402
from spectrafuse.losses import forgery_aware_supcon, spectrafuse_loss  # noqa: E402
from spectrafuse.metrics import binary_metrics, delong_test  # noqa: E402
from spectrafuse.models import build_model  # noqa: E402
from spectrafuse.models.spectral import BlockDCT, band_masks, dct_matrix  # noqa: E402


def test_dct_orthonormal_and_bands():
    D = dct_matrix(8)
    assert torch.allclose(D @ D.T, torch.eye(8), atol=1e-5)
    m = band_masks(8)
    assert m.sum(1).tolist() == [6.0, 22.0, 36.0] and torch.all(m.sum(0) == 1)
    x = torch.rand(2, 1, 32, 32)
    C = BlockDCT(8)(x)
    assert C.shape == (2, 64, 4, 4)
    assert torch.allclose(C[:, 0], x.unfold(2, 8, 8).unfold(3, 8, 8).mean((-1, -2))[:, 0] * 8, atol=1e-4)


def test_spectrafuse_forward_backward_and_ablations():
    torch.manual_seed(0)
    x = torch.randn(4, 3, 256, 256)
    y = torch.tensor([0.0, 1.0, 1.0, 1.0]); t = torch.tensor([0, 3, 1, 2])
    for kw in [{}, {"fusion": "concat"}, {"fusion": "add"}, {"fusion": "none"},
               {"use_dct": False}, {"use_srm": False}, {"use_radial": False}]:
        m = build_model("spectrafuse", pretrained=False, **kw).train()
        out = m(x)
        assert out["logit"].shape == (4,) and out["proj"].shape == (4, 128)
        L = spectrafuse_loss(out, y, t)
        L["total"].backward()
        g = sum(p.grad.abs().sum() for p in m.parameters() if p.grad is not None)
        assert torch.isfinite(L["total"]) and g > 0, kw


def test_baselines():
    x = torch.randn(2, 3, 256, 256)
    for n in ["meso4", "mesoinception4", "xception", "resnet50", "efficientnet_b4", "vit_b16", "swin_t", "univfd"]:
        assert build_model(n, pretrained=False).eval()(x)["logit"].shape == (2,), n


def test_augmentations():
    rng = np.random.default_rng(0)
    img = (np.random.default_rng(1).random((256, 256, 3)) * 255).astype(np.uint8)
    sbi, mask = self_blend(img, rng)
    assert sbi.shape == img.shape and mask.max() <= 1.0
    for _ in range(6):
        sas, op = spectral_artifact_synthesis(img, rng, mask)
        assert sas.shape == img.shape and sas.dtype == np.uint8
    for k, lv in DEGRADATION_LEVELS.items():
        for v in lv:
            assert degrade(img, k, v, rng).shape == img.shape
    assert degrade(img, "mixed", 3, rng).shape == img.shape


def test_metrics_and_delong():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(500), np.ones(500)].astype(int)
    p1 = np.r_[rng.normal(0, 1, 500), rng.normal(1.5, 1, 500)]
    p2 = np.r_[rng.normal(0, 1, 500), rng.normal(0.8, 1, 500)]
    from sklearn.metrics import roc_auc_score
    r = delong_test(y, p1, p2)
    assert abs(r["auc1"] - roc_auc_score(y, p1)) < 1e-9 and r["p"] < 1e-3
    m = binary_metrics(y, 1 / (1 + np.exp(-p1)))
    assert 0 <= m["f1"] <= 1 and abs(m["f1"] - 2 * m["precision"] * m["recall"] / (m["precision"] + m["recall"])) < 1e-12


def test_supcon_prefers_clustered_embeddings():
    t = torch.tensor([0, 0, 1, 1, 2, 2])
    good = torch.eye(3).repeat_interleave(2, 0) + 0.01 * torch.randn(6, 3)
    bad = torch.randn(6, 3)
    assert forgery_aware_supcon(good, t) < forgery_aware_supcon(bad, t)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
