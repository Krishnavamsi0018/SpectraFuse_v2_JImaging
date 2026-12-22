"""Baseline CNN detectors re-implemented for a controlled comparison.

MesoNet-4 / MesoInception-4 (Afchar et al., 2018), Xception (Chollet, 2017; as used by
Rössler et al., 2019), ResNet-50 (He et al., 2016) and EfficientNet-B4 (Tan & Le, 2019).
Frequency-aware and generalisation-oriented baselines (F3-Net, SPSL, SRM, RECCE, UCF, SBI,
Capsule-Forensics) are trained with their official DeepfakeBench implementations on the
same MGF-Bench manifests (see tools/export_deepfakebench_json.py).
All baselines return a dict with key "logit" so they share the training/evaluation loop.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class _Wrap(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        return {"logit": self.net(x).squeeze(1)}


# ----------------------------------------------------------------------------- MesoNet
class Meso4(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(True), nn.BatchNorm2d(8), nn.MaxPool2d(2),
            nn.Conv2d(8, 8, 5, padding=2), nn.ReLU(True), nn.BatchNorm2d(8), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 5, padding=2), nn.ReLU(True), nn.BatchNorm2d(16), nn.MaxPool2d(2),
            nn.Conv2d(16, 16, 5, padding=2), nn.ReLU(True), nn.BatchNorm2d(16), nn.MaxPool2d(4),
        )
        self.c = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.LazyLinear(16), nn.LeakyReLU(0.1),
                               nn.Dropout(0.5), nn.Linear(16, 1))

    def forward(self, x):
        return {"logit": self.c(self.f(x)).squeeze(1)}


class _Inception(nn.Module):
    def __init__(self, cin, a, b, c, d):
        super().__init__()
        self.b1 = nn.Conv2d(cin, a, 1)
        self.b2 = nn.Sequential(nn.Conv2d(cin, b, 1), nn.ReLU(True), nn.Conv2d(b, b, 3, padding=1))
        self.b3 = nn.Sequential(nn.Conv2d(cin, c, 1), nn.ReLU(True), nn.Conv2d(c, c, 3, padding=2, dilation=2))
        self.b4 = nn.Sequential(nn.Conv2d(cin, d, 1), nn.ReLU(True), nn.Conv2d(d, d, 3, padding=3, dilation=3))
        self.bn = nn.BatchNorm2d(a + b + c + d)

    def forward(self, x):
        y = torch.cat([F.relu(self.b1(x)), F.relu(self.b2(x)), F.relu(self.b3(x)), F.relu(self.b4(x))], 1)
        return F.max_pool2d(self.bn(y), 2)


class MesoInception4(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            _Inception(3, 1, 4, 4, 2), _Inception(11, 2, 4, 4, 2),
            nn.Conv2d(12, 16, 5, padding=2), nn.ReLU(True), nn.BatchNorm2d(16), nn.MaxPool2d(2),
            nn.Conv2d(16, 16, 5, padding=2), nn.ReLU(True), nn.BatchNorm2d(16), nn.MaxPool2d(4),
        )
        self.c = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.LazyLinear(16), nn.LeakyReLU(0.1),
                               nn.Dropout(0.5), nn.Linear(16, 1))

    def forward(self, x):
        return {"logit": self.c(self.f(x)).squeeze(1)}


# ----------------------------------------------------------------------------- Xception
class SepConv(nn.Module):
    def __init__(self, cin, cout, k=3, s=1, p=1):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, k, s, p, groups=cin, bias=False)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)

    def forward(self, x):
        return self.pw(self.dw(x))


class XBlock(nn.Module):
    def __init__(self, cin, cout, reps, stride=1, start_relu=True, grow_first=True):
        super().__init__()
        self.skip = None
        if cout != cin or stride != 1:
            self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        layers, c = [], cin
        if grow_first:
            layers += [nn.ReLU(False), SepConv(cin, cout), nn.BatchNorm2d(cout)]
            c = cout
        for _ in range(reps - 1):
            layers += [nn.ReLU(False), SepConv(c, c), nn.BatchNorm2d(c)]
        if not grow_first:
            layers += [nn.ReLU(False), SepConv(cin, cout), nn.BatchNorm2d(cout)]
        if not start_relu:
            layers = layers[1:]
        if stride != 1:
            layers.append(nn.MaxPool2d(3, stride, 1))
        self.rep = nn.Sequential(*layers)

    def forward(self, x):
        return self.rep(x) + (self.skip(x) if self.skip is not None else x)


class Xception(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 0, bias=False), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 64, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(True),
            XBlock(64, 128, 2, 2, start_relu=False), XBlock(128, 256, 2, 2), XBlock(256, 728, 2, 2),
        )
        self.middle = nn.Sequential(*[XBlock(728, 728, 3, 1) for _ in range(8)])
        self.exit = nn.Sequential(
            XBlock(728, 1024, 2, 2, grow_first=False),
            SepConv(1024, 1536), nn.BatchNorm2d(1536), nn.ReLU(True),
            SepConv(1536, 2048), nn.BatchNorm2d(2048), nn.ReLU(True),
        )
        self.fc = nn.Linear(2048, 1)

    def forward(self, x):
        x = self.exit(self.middle(self.entry(x)))
        return {"logit": self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1)).squeeze(1)}


# ----------------------------------------------------------------------------- torchvision
def resnet50(pretrained=True):
    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return _Wrap(m)


def efficientnet_b4(pretrained=True):
    m = torchvision.models.efficientnet_b4(
        weights=torchvision.models.EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None)
    m.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.classifier[1].in_features, 1))
    return _Wrap(m)


def xception(pretrained=True):
    """ImageNet weights: if `timm` is installed, copy them from timm's legacy_xception."""
    net = Xception()
    if pretrained:
        try:
            import timm  # noqa: F401
            src = timm.create_model("legacy_xception", pretrained=True)
            own = net.state_dict()
            own_keys = [k for k in own if not k.startswith("fc.")]
            src_vals = [v for k, v in src.state_dict().items() if not k.startswith("fc.")]
            # both implementations register tensors in the same order (skip -> rep, conv -> bn)
            if len(own_keys) == len(src_vals) and all(own[k].shape == v.shape for k, v in zip(own_keys, src_vals)):
                net.load_state_dict(dict(zip(own_keys, src_vals)), strict=False)
            else:
                print("[xception] layout mismatch with timm weights; training from scratch")
        except Exception as e:  # pragma: no cover
            print(f"[xception] ImageNet weights unavailable ({e}); training from scratch")
    return net


# ----------------------------------------------------------------------------- transformers / foundation model
class _Resize(nn.Module):
    """Wraps a backbone that needs a fixed input size (ViT-B/16: 224)."""

    def __init__(self, net, size):
        super().__init__()
        self.net, self.size = net, size

    def forward(self, x):
        if x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return {"logit": self.net(x).squeeze(1)}


def vit_b16(pretrained=True):
    """ViT-B/16 (Dosovitskiy et al., 2021), ImageNet weights from torchvision, fully fine-tuned."""
    m = torchvision.models.vit_b_16(weights=torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
    m.heads = nn.Linear(m.hidden_dim, 1)
    return _Resize(m, 224)


def swin_t(pretrained=True):
    """Swin-T (Liu et al., 2021), ImageNet weights from torchvision, fully fine-tuned (256x256 input)."""
    m = torchvision.models.swin_t(weights=torchvision.models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None)
    m.head = nn.Linear(m.head.in_features, 1)
    return _Wrap(m)


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


class _TVClipLike(nn.Module):
    """Architecture-equivalent CLIP ViT-L/14 image tower (random weights). Used only for unit tests and for
    parameter/MAC counting when the real CLIP weights are not installed."""

    def __init__(self):
        super().__init__()
        self.vit = torchvision.models.vision_transformer.VisionTransformer(
            image_size=224, patch_size=14, num_layers=24, num_heads=16, hidden_dim=1024, mlp_dim=4096)
        self.vit.heads = nn.Identity()
        self.proj = nn.Linear(1024, 768, bias=False)

    def forward(self, x):
        return self.proj(self.vit(x))


def _clip_vitl14(pretrained):
    try:  # open_clip: pip install open_clip_torch
        import open_clip
    except ImportError:
        open_clip = None
    if open_clip is not None:
        # always built exactly as in training (OpenAI weights, QuickGELU), also when loading a checkpoint
        # (pretrained=False): a weightless build could differ in activation; the checkpoint then sets the weights
        import os  # SF_TEST_RANDOM_CLIP=1: random (but seeded, reproducible) weights, for offline unit tests only
        if os.environ.get("SF_TEST_RANDOM_CLIP"):
            torch.manual_seed(0)
        model, _, _ = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained=None if os.environ.get("SF_TEST_RANDOM_CLIP") else "openai")
        return model.visual
    if not pretrained:
        return _TVClipLike()
    from transformers import CLIPVisionModelWithProjection  # pip install transformers

    class _HF(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14")

        def forward(self, x):
            return self.m(pixel_values=x).image_embeds

    return _HF()


class UnivFD(nn.Module):
    """UnivFD (Ojha et al., 2023): frozen CLIP ViT-L/14 image features + a linear classifier."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = _clip_vitl14(pretrained).eval()
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.fc = nn.Linear(768, 1)
        self.register_buffer("a", (torch.tensor(IMNET_STD) / torch.tensor(CLIP_STD)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("b", ((torch.tensor(IMNET_MEAN) - torch.tensor(CLIP_MEAN)) / torch.tensor(CLIP_STD))
                             .view(1, 3, 1, 1), persistent=False)

    def train(self, mode=True):  # the CLIP tower always stays in eval mode
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = x * self.a + self.b  # ImageNet normalization -> CLIP normalization
        # frozen tower: no graph while training the probe; in eval mode keep the graph when the caller needs
        # input gradients (white-box attacks, Grad-CAM); ordinary evaluation already runs under no_grad
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.training):
            f = self.backbone(x).float()
        return {"logit": self.fc(f).squeeze(1)}


BASELINES = {
    "vit_b16": vit_b16,
    "swin_t": swin_t,
    "univfd": lambda pretrained=True: UnivFD(pretrained),
    "meso4": lambda pretrained=True: Meso4(),
    "mesoinception4": lambda pretrained=True: MesoInception4(),
    "xception": xception,
    "resnet50": resnet50,
    "efficientnet_b4": efficientnet_b4,
}


def build_baseline(name: str, pretrained: bool = True) -> nn.Module:
    m = BASELINES[name.lower()](pretrained=pretrained)
    with torch.no_grad():  # materialise LazyLinear layers
        m.eval()(torch.zeros(1, 3, 256, 256))
    return m.train()
