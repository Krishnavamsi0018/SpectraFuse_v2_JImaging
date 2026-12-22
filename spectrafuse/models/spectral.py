"""Spectral (frequency / noise-residual) stream of SpectraFuse.

Components
----------
BlockDCT                 8x8 block DCT-II of the luminance channel (JPEG-aligned grid).
AdaptiveFrequencyBandGate (AFBG)  learnable low/mid/high band masks + content-adaptive gates.
SRMResidual              fixed SRM high-pass filters (Fridrich & Kodovsky, 2012).
RadialSpectrumEncoder    azimuthally averaged log power spectrum -> global spectral token.
SpectralStream           fuses the DCT and SRM branches into a stride-16 feature map.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- DCT
def dct_matrix(n: int = 8) -> torch.Tensor:
    """Orthonormal DCT-II basis matrix D (n x n) so that C = D X D^T."""
    m = torch.zeros(n, n)
    for k in range(n):
        a = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for i in range(n):
            m[k, i] = a * math.cos(math.pi * (2 * i + 1) * k / (2 * n))
    return m


def band_masks(n: int = 8, low_max: int = 2, mid_max: int = 6) -> torch.Tensor:
    """Binary masks (3, n*n) splitting DCT coefficients by u+v into low / mid / high bands.

    For n = 8 this gives 6 low, 22 mid and 36 high-frequency coefficients.
    """
    u = torch.arange(n).view(n, 1).expand(n, n)
    v = torch.arange(n).view(1, n).expand(n, n)
    s = (u + v).reshape(-1)
    low = (s <= low_max).float()
    mid = ((s > low_max) & (s <= mid_max)).float()
    high = (s > mid_max).float()
    return torch.stack([low, mid, high], 0)


class BlockDCT(nn.Module):
    """(B,1,H,W) -> (B, b*b, H/b, W/b) block DCT coefficient planes."""

    def __init__(self, block: int = 8):
        super().__init__()
        self.b = block
        self.register_buffer("D", dct_matrix(block), persistent=False)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        B, _, H, W = y.shape
        b = self.b
        assert H % b == 0 and W % b == 0, "input size must be a multiple of the block size"
        x = y.squeeze(1).unfold(1, b, b).unfold(2, b, b)  # B, H/b, W/b, b, b
        x = self.D @ x @ self.D.T
        return x.reshape(B, H // b, W // b, b * b).permute(0, 3, 1, 2).contiguous()


def signed_log(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


class AdaptiveFrequencyBandGate(nn.Module):
    """AFBG: learnable soft band masks a_k = m_k + tanh(r_k) and content-adaptive band gates g_k(x).

    Output = concat_k [ g_k * (a_k ⊙ C) ]  ->  (B, 3*b*b, H/b, W/b)
    """

    def __init__(self, block: int = 8, reduction: int = 4, learnable: bool = True):
        super().__init__()
        nb = block * block
        self.register_buffer("m", band_masks(block), persistent=False)  # 3, 64
        self.r = nn.Parameter(torch.zeros(3, nb), requires_grad=learnable)  # L3 ablation: fixed masks
        self.gate = nn.Sequential(
            nn.Linear(3, 3 * reduction), nn.ReLU(inplace=True), nn.Linear(3 * reduction, 3)
        )
        self.last_gates: torch.Tensor | None = None

    def forward(self, C: torch.Tensor) -> torch.Tensor:
        C = signed_log(C)
        a = (self.m + torch.tanh(self.r)).clamp(0.0, 1.5)  # 3, 64 soft masks
        bands = [C * a[k].view(1, -1, 1, 1) for k in range(3)]
        energy = torch.stack([b.abs().mean(dim=(1, 2, 3)) for b in bands], dim=1)  # B,3
        g = torch.sigmoid(self.gate(torch.log1p(energy)))  # B,3
        self.last_gates = g.detach()
        return torch.cat([bands[k] * g[:, k].view(-1, 1, 1, 1) for k in range(3)], dim=1)


# --------------------------------------------------------------------------- SRM
def srm_kernels() -> torch.Tensor:
    k1 = torch.tensor([[-1, 2, -2, 2, -1],
                       [2, -6, 8, -6, 2],
                       [-2, 8, -12, 8, -2],
                       [2, -6, 8, -6, 2],
                       [-1, 2, -2, 2, -1]], dtype=torch.float32) / 12.0
    k2 = torch.tensor([[0, 0, 0, 0, 0],
                       [0, -1, 2, -1, 0],
                       [0, 2, -4, 2, 0],
                       [0, -1, 2, -1, 0],
                       [0, 0, 0, 0, 0]], dtype=torch.float32) / 4.0
    k3 = torch.tensor([[0, 0, 0, 0, 0],
                       [0, 0, 0, 0, 0],
                       [0, 1, -2, 1, 0],
                       [0, 0, 0, 0, 0],
                       [0, 0, 0, 0, 0]], dtype=torch.float32) / 2.0
    return torch.stack([k1, k2, k3], 0)  # 3,5,5


class SRMResidual(nn.Module):
    """Fixed SRM filters applied to RGB in [0,255]; truncated to [-T, T] as in steganalysis."""

    def __init__(self, T: float = 3.0):
        super().__init__()
        k = srm_kernels().unsqueeze(1).repeat(1, 3, 1, 1) / 3.0  # 3 out, 3 in
        self.register_buffer("w", k, persistent=False)
        self.T = T

    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        r = F.conv2d(x01 * 255.0, self.w, padding=2)
        return torch.clamp(r, -self.T, self.T) / self.T


# --------------------------------------------------------------------------- radial spectrum
class RadialSpectrumEncoder(nn.Module):
    """Azimuthally averaged log power spectrum of the grey image (R bins) -> MLP token."""

    def __init__(self, img_size: int = 256, bins: int = 64, out_dim: int = 256):
        super().__init__()
        H = W = img_size
        yy, xx = torch.meshgrid(torch.arange(H) - H // 2, torch.arange(W) - W // 2, indexing="ij")
        rad = torch.sqrt(yy.float() ** 2 + xx.float() ** 2) / (min(H, W) / 2)
        idx = torch.clamp((rad * bins).long(), max=bins - 1).reshape(-1)
        self.register_buffer("idx", idx, persistent=False)
        self.register_buffer("cnt", torch.bincount(idx, minlength=bins).float().clamp(min=1), persistent=False)
        self.bins = bins
        self.mlp = nn.Sequential(
            nn.Linear(bins, 2 * bins), nn.GELU(), nn.Linear(2 * bins, out_dim), nn.GELU()
        )

    @torch.no_grad()
    def spectrum(self, grey: torch.Tensor) -> torch.Tensor:
        g = grey - grey.mean(dim=(2, 3), keepdim=True)
        Fm = torch.fft.fftshift(torch.fft.fft2(g.float()), dim=(-2, -1))
        p = torch.log(Fm.abs() ** 2 + 1e-8).flatten(1)  # B, H*W
        out = torch.zeros(p.shape[0], self.bins, device=p.device, dtype=p.dtype)
        out.scatter_add_(1, self.idx.expand(p.shape[0], -1), p)
        out = out / self.cnt
        return (out - out.mean(1, keepdim=True)) / (out.std(1, keepdim=True) + 1e-6)

    def forward(self, grey: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.spectrum(grey))


# --------------------------------------------------------------------------- stream
def conv_bn_act(cin: int, cout: int, stride: int = 1, k: int = 3) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride, k // 2, bias=False), nn.BatchNorm2d(cout), nn.SiLU(inplace=True)
    )


class SpectralStream(nn.Module):
    """DCT/AFBG branch + SRM branch -> (B, out_ch, H/16, W/16)."""

    def __init__(self, out_ch: int = 160, use_dct: bool = True, use_srm: bool = True, block: int = 8,
                 learnable_bands: bool = True):
        super().__init__()
        assert use_dct or use_srm, "spectral stream needs at least one branch"
        self.use_dct, self.use_srm = use_dct, use_srm
        width = 0
        if use_dct:
            self.dct = BlockDCT(block)
            self.afbg = AdaptiveFrequencyBandGate(block, learnable=learnable_bands)
            self.dct_net = nn.Sequential(  # H/8 -> H/16
                conv_bn_act(3 * block * block, 128, 1, 1), conv_bn_act(128, 128, 1), conv_bn_act(128, 128, 2)
            )
            width += 128
        if use_srm:
            self.srm = SRMResidual()
            self.srm_net = nn.Sequential(  # H -> H/16
                conv_bn_act(3, 32, 2), conv_bn_act(32, 64, 2), conv_bn_act(64, 96, 2), conv_bn_act(96, 128, 2)
            )
            width += 128
        self.merge = conv_bn_act(width, out_ch, 1, 1)

    def forward(self, x01: torch.Tensor, grey: torch.Tensor) -> torch.Tensor:
        feats = []
        if self.use_dct:
            feats.append(self.dct_net(self.afbg(self.dct(grey * 255.0 - 128.0))))
        if self.use_srm:
            feats.append(self.srm_net(self.srm(x01)))
        return self.merge(torch.cat(feats, 1))

    @property
    def band_gates(self) -> torch.Tensor | None:
        return self.afbg.last_gates if self.use_dct else None
