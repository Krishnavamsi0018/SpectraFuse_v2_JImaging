"""Training objective: weighted BCE + auxiliary spectral BCE + forgery-aware supervised contrastive loss."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def forgery_aware_supcon(z: torch.Tensor, types: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al., 2020) over *fine-grained* forgery types.

    Positives share the same type id (real, SBI, SAS, or a specific manipulation method). Real faces
    therefore form one compact cluster while each forgery family keeps its own cluster, which stops the
    encoder from collapsing all training fakes onto a single generator-specific shortcut feature.
    """
    z = F.normalize(z.float(), dim=1)
    n = z.shape[0]
    sim = z @ z.t() / tau
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, float("-inf"))
    pos = (types[:, None] == types[None, :]) & ~eye
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    log_prob = log_prob.masked_fill(eye, 0.0)
    n_pos = pos.sum(1)
    valid = n_pos > 0
    if not valid.any():
        return z.sum() * 0.0
    return (-(log_prob * pos).sum(1)[valid] / n_pos[valid]).mean()


def spectrafuse_loss(out: dict, y: torch.Tensor, types: torch.Tensor, lam_aux: float = 0.3,
                     lam_con: float = 0.1, tau: float = 0.1, label_smoothing: float = 0.05) -> dict:
    n_pos = y.sum().clamp(min=1.0)
    n_neg = (1 - y).sum().clamp(min=1.0)
    pos_weight = (n_neg / n_pos).detach()  # balances the 1 real : 3 fake ratio of quad batches
    y_s = y * (1 - label_smoothing) + 0.5 * label_smoothing
    l_cls = F.binary_cross_entropy_with_logits(out["logit"].float(), y_s, pos_weight=pos_weight)
    losses = {"cls": l_cls}
    total = l_cls
    if "aux_logit" in out and lam_aux > 0:
        losses["aux"] = F.binary_cross_entropy_with_logits(out["aux_logit"].float(), y_s, pos_weight=pos_weight)
        total = total + lam_aux * losses["aux"]
    if "proj" in out and lam_con > 0:
        losses["con"] = forgery_aware_supcon(out["proj"], types, tau)
        total = total + lam_con * losses["con"]
    losses["total"] = total
    return losses
