"""Cross-Domain Attention Fusion (CDAF) and the simpler fusion operators used in the ablation."""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvPosEnc(nn.Module):
    """Depth-wise 3x3 convolutional positional encoding (resolution agnostic)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dw(x)


class CrossDomainAttentionFusion(nn.Module):
    """Bidirectional multi-head cross-attention between spatial (S) and spectral (P) tokens,
    followed by an element-wise gate and a zero-initialised LayerScale residual so that the
    ImageNet-pretrained spatial path is undisturbed at the start of training.

        S' = S + MHCA(LN(S), LN(P))          spatial queries  -> spectral keys/values
        P' = P + MHCA(LN(P), LN(S))          spectral queries -> spatial keys/values
        G  = sigmoid(W_g [S'; P'] + b_g)
        Z  = G ⊙ S' + (1 - G) ⊙ P'
        Z  = Z + FFN(LN(Z))
        out = S + gamma ⊙ Z
    """

    def __init__(self, dim: int = 160, heads: int = 8, mlp_ratio: float = 2.0, drop: float = 0.0):
        super().__init__()
        self.pe_s, self.pe_p = ConvPosEnc(dim), ConvPosEnc(dim)
        self.ln_s, self.ln_p = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.s2p = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.p2s = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.gate = nn.Linear(2 * dim, dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(hidden, dim))
        self.gamma = nn.Parameter(torch.zeros(dim))
        self.last_gate_mean: torch.Tensor | None = None

    def forward(self, S: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        B, C, H, W = S.shape
        s = self.pe_s(S).flatten(2).transpose(1, 2)  # B, N, C
        p = self.pe_p(P).flatten(2).transpose(1, 2)
        sn, pn = self.ln_s(s), self.ln_p(p)
        s2 = s + self.s2p(sn, pn, pn, need_weights=False)[0]
        p2 = p + self.p2s(pn, sn, sn, need_weights=False)[0]
        g = torch.sigmoid(self.gate(torch.cat([s2, p2], dim=-1)))
        self.last_gate_mean = g.detach().mean(dim=(1, 2))  # share of spatial evidence per image
        z = g * s2 + (1.0 - g) * p2
        z = z + self.ffn(z)
        out = S.flatten(2).transpose(1, 2) + self.gamma * z
        return out.transpose(1, 2).reshape(B, C, H, W)


class ConcatFusion(nn.Module):
    def __init__(self, dim: int = 160):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(2 * dim, dim, 1, bias=False), nn.BatchNorm2d(dim))

    def forward(self, S: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        return S + self.proj(torch.cat([S, P], 1))


class AddFusion(nn.Module):
    def forward(self, S: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        return S + P


def build_fusion(kind: str, dim: int, heads: int = 8) -> nn.Module:
    kind = kind.lower()
    if kind == "cdaf":
        return CrossDomainAttentionFusion(dim, heads)
    if kind == "concat":
        return ConcatFusion(dim)
    if kind == "add":
        return AddFusion()
    raise ValueError(f"unknown fusion '{kind}'")
