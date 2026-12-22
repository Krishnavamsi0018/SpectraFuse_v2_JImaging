"""Forgery-agnostic pseudo-fake synthesis and the degradation suite.

SBI  - Self-Blended Images (Shiohara & Yamasaki, CVPR 2022): blends a colour/frequency/geometry
       perturbed copy of a real face back onto itself -> generic blending-boundary artefacts.
SAS  - Spectral Artifact Synthesis (this work): passes a real face through a randomly initialised
       generator-style up-sampling operator (nearest / bilinear / transposed-conv / pixel-shuffle)
       -> periodic up-sampling fingerprints of GAN and latent-diffusion decoders (cf. Zhang et al.,
       2019 AutoGAN; Durall et al., 2020; Odena et al., 2016).
LDR  - Latent-Decoder Reconstruction pseudo-fakes are produced offline by
       tools/make_recon.py (public autoencoders unrelated to the test generators: Kandinsky 2.2 MoVQ, TAEF1).
Degradations - JPEG, Gaussian blur, down/up resizing, Gaussian noise, and mixed chains.
"""
from __future__ import annotations

import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull


# ============================================================================ masks
def face_mask(h: int, w: int, rng: np.random.Generator, landmarks: np.ndarray | None = None) -> np.ndarray:
    """Soft face mask in [0,1]: convex hull of landmarks if given, else a jittered ellipse."""
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    if landmarks is not None and len(landmarks) >= 3:
        pts = np.asarray(landmarks, dtype=np.float32)
        c = pts.mean(0, keepdims=True)
        pts = c + (pts - c) * rng.uniform(0.9, 1.1, size=(1, 2))  # random hull deformation
        hull = pts[ConvexHull(pts).vertices]
        draw.polygon([tuple(p) for p in hull], fill=255)
    else:
        cx, cy = w * rng.uniform(0.47, 0.53), h * rng.uniform(0.50, 0.58)
        ax, ay = w * rng.uniform(0.28, 0.36), h * rng.uniform(0.34, 0.44)
        draw.ellipse([cx - ax, cy - ay, cx + ax, cy + ay], fill=255)
    m = np.asarray(img, dtype=np.float32) / 255.0
    m = gaussian_filter(m, sigma=rng.uniform(3.0, 12.0))
    return np.clip(m / (m.max() + 1e-6), 0.0, 1.0)


# ============================================================================ SBI
def _color_jitter(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.9, 1.1))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.9, 1.1))
    im = ImageEnhance.Color(im).enhance(rng.uniform(0.85, 1.15))
    a = np.asarray(im).astype(np.int16) + rng.integers(-20, 21, size=(1, 1, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _freq_jitter(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    r = rng.random()
    if r < 0.33:
        return im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.2)))
    if r < 0.66:
        return im.filter(ImageFilter.UnsharpMask(radius=2, percent=int(rng.uniform(50, 150))))
    w, h = im.size
    s = rng.uniform(0.5, 0.85)
    return im.resize((int(w * s), int(h * s)), Image.BILINEAR).resize((w, h), Image.BILINEAR)


def _geo_jitter(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    w, h = im.size
    s = rng.uniform(0.95, 1.05)
    tx, ty = rng.uniform(-0.03, 0.03) * w, rng.uniform(-0.03, 0.03) * h
    cx, cy = w / 2, h / 2
    # inverse affine for PIL: maps output -> input coordinates
    a, e = 1 / s, 1 / s
    c = cx - a * (cx + tx)
    f = cy - e * (cy + ty)
    return im.transform((w, h), Image.AFFINE, (a, 0, c, 0, e, f), resample=Image.BILINEAR)


def self_blend(img: np.ndarray, rng: np.random.Generator, landmarks: np.ndarray | None = None
               ) -> tuple[np.ndarray, np.ndarray]:
    """Return (pseudo-fake uint8 HxWx3, blending mask float HxW)."""
    h, w = img.shape[:2]
    base = Image.fromarray(img)
    src = _geo_jitter(_freq_jitter(_color_jitter(base, rng), rng), rng)
    m = face_mask(h, w, rng, landmarks)
    m = m * rng.choice([0.25, 0.5, 0.75, 1.0, 1.0, 1.0])
    out = m[..., None] * np.asarray(src, np.float32) + (1 - m[..., None]) * img.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8), m


# ============================================================================ SAS
def _phase_normalised_kernel(rng: np.random.Generator, k: int = 4) -> torch.Tensor:
    ker = np.clip(1.0 + 0.35 * rng.standard_normal((3, 1, k, k)), 0.05, None).astype(np.float32)
    for a in range(2):
        for b in range(2):
            ker[:, :, a::2, b::2] /= ker[:, :, a::2, b::2].sum(axis=(2, 3), keepdims=True)
    return torch.from_numpy(ker)


def _upsample_stage(x: torch.Tensor, op: str, rng: np.random.Generator) -> torch.Tensor:
    if op == "nearest":
        return F.interpolate(x, scale_factor=2, mode="nearest")
    if op == "bilinear":
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    if op == "tconv":  # checkerboard-prone transposed convolution (Odena et al., 2016)
        return F.conv_transpose2d(x, _phase_normalised_kernel(rng), stride=2, padding=1, groups=3)
    if op == "pixelshuffle":  # sub-pixel convolution with slightly different colour mixing per phase
        w = np.tile(np.eye(3, dtype=np.float32)[:, None, :], (1, 4, 1)).reshape(12, 3)
        w = w + 0.06 * rng.standard_normal(w.shape).astype(np.float32)
        w = torch.from_numpy(w / w.sum(1, keepdims=True)).view(12, 3, 1, 1)
        y = F.conv2d(x, w)  # B,12,H,W ; channel order c*4 + phase
        return F.pixel_shuffle(y, 2)
    raise ValueError(op)


def spectral_artifact_synthesis(img: np.ndarray, rng: np.random.Generator,
                                mask: np.ndarray | None = None) -> tuple[np.ndarray, str]:
    """Return (pseudo-fake uint8 HxWx3, operator name)."""
    h, w = img.shape[:2]
    x = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    op = str(rng.choice(["nearest", "bilinear", "tconv", "tconv", "pixelshuffle"]))
    stages = int(rng.choice([1, 1, 2]))
    y = F.interpolate(x, scale_factor=1 / (2 ** stages), mode="area")
    for _ in range(stages):
        y = _upsample_stage(y, op, rng)
    y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False) if y.shape[-2:] != (h, w) else y
    # re-inject part of the original high-frequency detail so the result stays photo-realistic
    lam = float(rng.uniform(0.0, 0.5))
    blur = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
    y = y + lam * (x - blur)
    if mask is not None and rng.random() < 0.5:  # local (face-swap-like) vs. global (entire synthesis)
        m = torch.from_numpy(mask).float()[None, None]
        y = m * y + (1 - m) * x
    out = (y.clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
    return out, op


# ============================================================================ degradations
def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality))
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img
    return np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius=sigma)))


def resize(img: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 1:
        return img
    h, w = img.shape[:2]
    im = Image.fromarray(img).resize((max(8, int(w * scale)), max(8, int(h * scale))), Image.BILINEAR)
    return np.asarray(im.resize((w, h), Image.BILINEAR))


def noise(img: np.ndarray, sigma: float, rng: np.random.Generator | None = None) -> np.ndarray:
    if sigma <= 0:
        return img
    rng = rng or np.random.default_rng(0)
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


DEGRADATION_LEVELS = {  # severity 0 (clean) .. 4 (strongest); used for robustness evaluation
    "jpeg": [100, 90, 70, 50, 30],
    "blur": [0.0, 1.0, 2.0, 3.0, 4.0],
    "resize": [1.0, 0.75, 0.5, 0.35, 0.25],
    "noise": [0.0, 5.0, 10.0, 15.0, 20.0],
}


def degrade(img: np.ndarray, kind: str, level: float, rng: np.random.Generator | None = None) -> np.ndarray:
    if kind == "jpeg":
        return img if level >= 100 else jpeg(img, int(level))
    if kind == "blur":
        return blur(img, level)
    if kind == "resize":
        return resize(img, level)
    if kind == "noise":
        return noise(img, level, rng)
    if kind == "mixed":  # chain of 2-3 random degradations at a given severity index 0..4
        rng = rng or np.random.default_rng(0)
        sev = int(level)
        for k in rng.choice(list(DEGRADATION_LEVELS), size=int(rng.integers(2, 4)), replace=False):
            img = degrade(img, k, DEGRADATION_LEVELS[k][sev], rng)
        return img
    raise ValueError(kind)


def random_train_degradation(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Training-time degradation applied identically (in distribution) to real and fake samples."""
    if rng.random() < 0.3:
        img = jpeg(img, int(rng.integers(40, 101)))
    if rng.random() < 0.1:
        img = blur(img, float(rng.uniform(0.3, 1.5)))
    if rng.random() < 0.2:
        img = resize(img, float(rng.uniform(0.5, 0.95)))
    if rng.random() < 0.1:
        img = noise(img, float(rng.uniform(1, 8)), rng)
    return img


def radial_power_spectrum(img: np.ndarray, bins: int = 64) -> np.ndarray:
    """Numpy version of the azimuthal-average log power spectrum (used for analysis figures)."""
    g = img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) if img.ndim == 3 else img.astype(np.float32)
    g = g - g.mean()
    P = np.log(np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2 + 1e-8)
    h, w = g.shape
    yy, xx = np.mgrid[:h, :w]
    r = np.sqrt((yy - h // 2) ** 2 + (xx - w // 2) ** 2) / (min(h, w) / 2)
    idx = np.clip((r * bins).astype(int), 0, bins - 1)
    s = np.bincount(idx.ravel(), P.ravel(), minlength=bins) / np.maximum(np.bincount(idx.ravel(), minlength=bins), 1)
    return s


__all__ = ["face_mask", "self_blend", "spectral_artifact_synthesis", "degrade", "DEGRADATION_LEVELS",
           "random_train_degradation", "radial_power_spectrum", "jpeg", "blur", "resize", "noise"]
