"""SpectraFuse: spatial–spectral cross-attention network for generalisable face-forgery detection."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .fusion import build_fusion
from .spectral import RadialSpectrumEncoder, SpectralStream

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class SpectraFuseConfig:
    img_size: int = 256
    pretrained: bool = True
    use_dct: bool = True
    use_srm: bool = True
    use_radial: bool = True
    learnable_bands: bool = True  # False = fixed band masks (ablation L3)
    fusion: str = "cdaf"          # cdaf | concat | add | none (spatial only)
    heads: int = 8
    embed_dim: int = 512
    proj_dim: int = 128           # contrastive projection head
    radial_bins: int = 64
    radial_dim: int = 256
    dropout: float = 0.3


class SpectraFuse(nn.Module):
    """Input: ImageNet-normalised RGB face crops (B,3,256,256). Output: dict of tensors."""

    def __init__(self, cfg: SpectraFuseConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or SpectraFuseConfig()
        weights = torchvision.models.EfficientNet_B4_Weights.IMAGENET1K_V1 if cfg.pretrained else None
        eff = torchvision.models.efficientnet_b4(weights=weights)
        self.spatial_lo = eff.features[:6]   # stride 16, 160 channels
        self.spatial_hi = eff.features[6:]   # stride 32, 1792 channels
        c_mid, c_out = 160, 1792
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

        self.use_spectral = cfg.fusion != "none"
        if self.use_spectral:
            self.spectral = SpectralStream(c_mid, cfg.use_dct, cfg.use_srm, learnable_bands=cfg.learnable_bands)
            self.fusion = build_fusion(cfg.fusion, c_mid, cfg.heads)
            self.aux_head = nn.Linear(c_mid, 1)
        self.use_radial = cfg.use_radial and self.use_spectral
        if self.use_radial:
            self.radial = RadialSpectrumEncoder(cfg.img_size, cfg.radial_bins, cfg.radial_dim)
        feat_dim = c_out + (cfg.radial_dim if self.use_radial else 0)
        self.neck = nn.Sequential(nn.Linear(feat_dim, cfg.embed_dim), nn.BatchNorm1d(cfg.embed_dim),
                                  nn.ReLU(inplace=True), nn.Dropout(cfg.dropout))
        self.head = nn.Linear(cfg.embed_dim, 1)
        self.proj = nn.Sequential(nn.Linear(cfg.embed_dim, cfg.embed_dim), nn.ReLU(inplace=True),
                                  nn.Linear(cfg.embed_dim, cfg.proj_dim))

    # parameter groups: pretrained backbone vs. newly initialised modules
    def param_groups(self, lr_backbone: float, lr_new: float, wd: float):
        bb = list(self.spatial_lo.parameters()) + list(self.spatial_hi.parameters())
        bb_ids = {id(p) for p in bb}
        new = [p for p in self.parameters() if id(p) not in bb_ids]
        return [{"params": bb, "lr": lr_backbone, "weight_decay": wd},
                {"params": new, "lr": lr_new, "weight_decay": wd}]

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        s16 = self.spatial_lo(x)
        tokens = []
        if self.use_spectral:
            x01 = (x * self.std + self.mean).clamp(0, 1)
            grey = (0.299 * x01[:, 0:1] + 0.587 * x01[:, 1:2] + 0.114 * x01[:, 2:3])
            p16 = self.spectral(x01, grey)
            out["aux_logit"] = self.aux_head(F.adaptive_avg_pool2d(p16, 1).flatten(1)).squeeze(1)
            s16 = self.fusion(s16, p16)
            if self.use_radial:
                tokens.append(self.radial(grey))
        feat = F.adaptive_avg_pool2d(self.spatial_hi(s16), 1).flatten(1)
        h =self.neck(torch.cat([feat] + tokens, dim=1))
        out["embed"] = h
        out["proj"] = F.normalize(self.proj(h), dim=1)
        out["logit"] = self.head(h).squeeze(1)
        return out

    @torch.no_grad()
    def interpretability_state(self) -> dict[str, torch.Tensor | None]:
        """Band gates of AFBG (B,3) and mean CDAF gate (B,) from the last forward pass."""
        if not self.use_spectral:
            return {"band_gates": None, "fusion_gate": None}
        fg = getattr(self.fusion, "last_gate_mean", None)
        return {"band_gates": self.spectral.band_gates, "fusion_gate": fg}


def build_spectrafuse(**kwargs) -> SpectraFuse:
    return SpectraFuse(SpectraFuseConfig(**kwargs))
