"""SpectraFuse-v2: multi-layer CLIP semantic stream + spatial-spectral forensic expert + attention fusion head.

Streams (both frozen at fusion time)
    semantic   CLIP ViT-L/14 image tower (OpenAI weights); the class token after every second transformer block
               (12 tokens, 1024-d) is read out, so that low-level as well as semantic evidence is available.
    forensic   the SpectraFuse spatial-spectral network (EfficientNet-B4 + DCT/AFBG + SRM + CDAF), trained on the
               same training data; its 512-d embedding is one extra token.
Fusion head (the only part trained in stage 2)
    per-layer LayerNorm + shared projection to d, learned layer / stream embeddings, attention pooling with a learned
    query over the 12 layer tokens and the expert token, MLP classifier and a projection head for FA-SupCon.
    Stream dropout removes the expert token for a random half of the training samples, so the semantic stream has to
    be discriminative on its own and the head cannot rely on a single stream.

The head can be trained on cached stream outputs (train_head.py) and is then plugged into this pixel-level module
for evaluation, robustness tests, white-box attacks and Grad-CAM.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import CLIP_MEAN, CLIP_STD, IMNET_MEAN, IMNET_STD, _clip_vitl14

CLIP_LAYERS = tuple(range(1, 24, 2))  # 0-based block indices -> outputs of blocks 2, 4, ..., 24


class ClipMultiLayer(nn.Module):
    """Frozen CLIP ViT-L/14 tower returning the class token of selected blocks and the final image embedding."""

    def __init__(self, pretrained: bool = True, layers=CLIP_LAYERS):
        super().__init__()
        self.visual = _clip_vitl14(pretrained).eval()
        for p in self.visual.parameters():
            p.requires_grad = False
        self.layers = tuple(layers)
        self.register_buffer("a", (torch.tensor(IMNET_STD) / torch.tensor(CLIP_STD)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("b", ((torch.tensor(IMNET_MEAN) - torch.tensor(CLIP_MEAN)) / torch.tensor(CLIP_STD))
                             .view(1, 3, 1, 1), persistent=False)
        self._acts: dict[int, torch.Tensor] = {}
        blocks = self._blocks()
        for i in self.layers:
            blocks[i].register_forward_hook(self._hook(i))

    def _blocks(self):
        v = self.visual
        if hasattr(v, "transformer") and hasattr(v.transformer, "resblocks"):  # open_clip
            return v.transformer.resblocks
        if hasattr(v, "vit"):  # architecture-equivalent stand-in (tests only)
            return v.vit.encoder.layers
        raise RuntimeError("unsupported CLIP tower")

    def _hook(self, i):
        def f(_m, _inp, out):
            out = out[0] if isinstance(out, tuple) else out
            # open_clip blocks are (N, B, D) or (B, N, D) depending on version: the token axis has 257 entries
            self._acts[i] = out[0] if out.shape[0] == 257 and out.shape[1] != 257 else out[:, 0]
        return f

    def train(self, mode=True):  # the tower always stays in eval mode
        super().train(mode)
        self.visual.eval()
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False) * self.a + self.b
        self._acts = {}
        final = self.visual(x)
        cls = torch.stack([self._acts[i] for i in self.layers], dim=1)  # (B, L, 1024)
        return {"cls": cls, "final": final}


@dataclass
class HeadConfig:
    mode: str = "layers"          # layers = attention head over multi-layer tokens | final = linear probe (UnivFD)
    n_layers: int = len(CLIP_LAYERS)
    clip_dim: int = 1024
    final_dim: int = 768
    expert_dim: int = 0           # 0 = no forensic expert token
    final_token: bool = False     # layers mode: add the final (projected) CLIP embedding as one more token
    d: int = 256
    heads: int = 4
    dropout: float = 0.1
    drop_expert: float = 0.5      # stream dropout (training only)
    proj_dim: int = 128


class FusionHead(nn.Module):
    def __init__(self, cfg: HeadConfig | None = None):
        super().__init__()
        self.cfg = c = cfg or HeadConfig()
        if c.mode == "final":
            self.fc = nn.Linear(c.final_dim + c.expert_dim, 1)
            return
        self.ln = nn.ModuleList([nn.LayerNorm(c.clip_dim) for _ in range(c.n_layers)])
        self.proj_in = nn.Linear(c.clip_dim, c.d)
        self.pos = nn.Parameter(torch.zeros(1, c.n_layers + int(c.final_token) + (1 if c.expert_dim else 0), c.d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        if c.final_token:
            self.final_in = nn.Sequential(nn.LayerNorm(c.final_dim), nn.Linear(c.final_dim, c.d))
        if c.expert_dim:
            self.expert_in = nn.Sequential(nn.LayerNorm(c.expert_dim), nn.Linear(c.expert_dim, c.d))
        self.query = nn.Parameter(torch.zeros(1, 1, c.d))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.attn = nn.MultiheadAttention(c.d, c.heads, dropout=c.dropout, batch_first=True)
        self.norm = nn.LayerNorm(c.d)
        self.mlp = nn.Sequential(nn.Linear(c.d, c.d), nn.GELU(), nn.Dropout(c.dropout))
        self.cls = nn.Linear(c.d, 1)
        self.proj = nn.Sequential(nn.Linear(c.d, c.d), nn.ReLU(inplace=True), nn.Linear(c.d, c.proj_dim))
        self.last_weights: torch.Tensor | None = None

    def forward(self, cls: torch.Tensor | None = None, final: torch.Tensor | None = None,
                expert: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        c = self.cfg
        if c.mode == "final":
            f = final.float() if not c.expert_dim else torch.cat([final.float(), expert.float()], 1)
            return {"logit": self.fc(f).squeeze(1)}
        cls = cls.float()
        tok = torch.stack([self.ln[i](cls[:, i]) for i in range(c.n_layers)], 1)
        tok = self.proj_in(tok)
        mask = None
        if c.final_token:
            tok = torch.cat([tok, self.final_in(final.float()).unsqueeze(1)], 1)
        if c.expert_dim:  # the expert token is always the last one (stream dropout masks it)
            tok = torch.cat([tok, self.expert_in(expert.float()).unsqueeze(1)], 1)
            if self.training and c.drop_expert > 0:
                drop = torch.rand(tok.shape[0], device=tok.device) < c.drop_expert
                mask = torch.zeros(tok.shape[0], tok.shape[1], dtype=torch.bool, device=tok.device)
                mask[:, -1] = drop  # True = ignored by attention
        tok = tok + self.pos
        q = self.query.expand(tok.shape[0], -1, -1)
        h, w = self.attn(q, tok, tok, key_padding_mask=mask, need_weights=True)
        self.last_weights = w.detach().squeeze(1)  # (B, tokens): which layers / stream the head attends to
        h = self.norm(h.squeeze(1))
        h = h + self.mlp(h)
        return {"logit": self.cls(h).squeeze(1), "embed": h, "proj": F.normalize(self.proj(h), dim=1)}


class SpectraFuseV2(nn.Module):
    """Pixel-level model: ImageNet-normalised 256x256 face crops -> dict(logit, embed)."""

    frozen_prefixes = ("clip.",)  # loaded from the public CLIP weights, not stored in checkpoints

    def __init__(self, head: dict | None = None, expert: dict | None = None, pretrained: bool = True,
                 heads: list | None = None):
        """`head`: one fusion head. `heads`: several heads on the same frozen streams whose probabilities are
        averaged (the final SpectraFuse-v2 detector: layer-token head + final-embedding head)."""
        super().__init__()
        self.clip = ClipMultiLayer(pretrained)
        hcs = [HeadConfig(**h) for h in heads] if heads else [HeadConfig(**(head or {}))]
        self.expert = None
        if any(h.expert_dim for h in hcs):
            from .spectrafuse import build_spectrafuse
            self.expert = build_spectrafuse(pretrained=False, **(expert or {})).eval()
            for p in self.expert.parameters():
                p.requires_grad = False
        if heads:
            self.heads = nn.ModuleList([FusionHead(h) for h in hcs])
            self.head = None
        else:
            self.head = FusionHead(hcs[0])

    def train(self, mode=True):
        super().train(mode)
        self.clip.eval()
        if self.expert is not None:
            self.expert.eval()
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        s = self.clip(x)
        e = self.expert(x)["embed"] if self.expert is not None else None
        if self.head is not None:
            return self.head(cls=s["cls"], final=s["final"], expert=e)
        outs = [h(cls=s["cls"], final=s["final"], expert=e) for h in self.heads]
        p = torch.stack([torch.sigmoid(o["logit"].double()) for o in outs]).mean(0).clamp(1e-15, 1 - 1e-15)
        res = {"logit": (torch.log(p) - torch.log1p(-p)).float()}  # logit of the averaged probability
        emb = [o["embed"] for o in outs if "embed" in o]
        if emb:
            res["embed"] = emb[0]
        return res

    def trainable_state_dict(self) -> dict:
        return {k: v for k, v in self.state_dict().items() if not k.startswith(self.frozen_prefixes)}

    @torch.no_grad()
    def interpretability_state(self) -> dict:
        hs = [self.head] if self.head is not None else list(self.heads)
        w = next((h.__dict__.get("last_weights") for h in hs if h.cfg.mode == "layers"), None)
        return {"band_gates": None, "fusion_gate": None, "layer_weights": w}


def build_spectrafuse_v2(head: dict | None = None, expert: dict | None = None, pretrained: bool = True,
                         heads: list | None = None, **_):
    return SpectraFuseV2(head, expert, pretrained, heads)
