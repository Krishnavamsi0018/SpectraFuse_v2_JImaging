"""Evaluation metrics: Acc / Precision / Recall / F1 / AUC / AP / EER, video-level aggregation,
bootstrap confidence intervals and the DeLong test for correlated ROC curves (fast version of
Sun & Xu, 2014)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def eer(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def binary_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    yhat = (p >= thr).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum()); tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum()); fn = int(((yhat == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    out = {"acc": (tp + tn) / len(y), "precision": prec, "recall": rec, "f1": f1,
           "tp": tp, "tn": tn, "fp": fp, "fn": fn}
    if len(np.unique(y)) == 2:
        out.update(auc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)), eer=eer(y, p))
    return out


def video_level(y: np.ndarray, p: np.ndarray, video_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Average frame probabilities per video (labels are constant within a video)."""
    acc = defaultdict(list); lab = {}
    for yi, pi, v in zip(y, p, video_ids):
        acc[v].append(pi); lab[v] = yi
    keys = sorted(acc)
    return np.array([lab[k] for k in keys]), np.array([float(np.mean(acc[k])) for k in keys])


def bootstrap_auc_ci(y: np.ndarray, p: np.ndarray, n: int = 1000, alpha: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _fast_delong(preds: np.ndarray, m: int):
    """preds: (k, N) with the first m columns positives. Returns (aucs, covariance)."""
    n = preds.shape[1] - m
    tx = np.vstack([rankdata(r[:m]) for r in preds])
    ty = np.vstack([rankdata(r[m:]) for r in preds])
    tz = np.vstack([rankdata(r) for r in preds])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def delong_test(y: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict:
    """Two-sided DeLong test of H0: AUC(p1) == AUC(p2) on the same samples."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="stable")
    m = int(y.sum())
    aucs, cov = _fast_delong(np.vstack([p1, p2])[:, order], m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(max(var, 1e-12))
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "z": float(z), "p": float(2 * norm.sf(abs(z)))}


def roc_points(y: np.ndarray, p: np.ndarray, n: int = 200) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    grid = np.linspace(0, 1, n)
    return {"fpr": grid.round(4).tolist(), "tpr": np.interp(grid, fpr, tpr).round(4).tolist()}
