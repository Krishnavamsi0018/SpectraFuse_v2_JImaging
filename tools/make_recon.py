"""Decoder-reconstruction (LDR) pseudo-fakes: every REAL training face is encoded and decoded once by a public image
autoencoder that does NOT belong to any test generator (the Stable Diffusion v1.x / SDXL autoencoders are excluded on
purpose, because the DFF-T2I and DFF-Inpaint test faces were made with Stable Diffusion v1.5).

    python tools/make_recon.py --manifest /tmp/mgf/p1_train.csv --out /tmp/recon --ae movq --device cuda:0

Autoencoders (diffusers):
    movq   Kandinsky 2.2 MoVQ decoder (vector-quantised, 4 channels; Apache-2.0)  kandinsky-community/kandinsky-2-2-decoder/movq
    taef1  TAEF1, tiny autoencoder of the FLUX.1 latent space (16 channels; MIT)    madebyollin/taef1
Writes <out>/<ae>/<recon_name(row)> (PNG, lossless) for the real rows of the requested splits.
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spectrafuse.data.datasets import load_rgb, read_manifest, recon_name  # noqa: E402

AES = {"movq": ("kandinsky-community/kandinsky-2-2-decoder", "movq", "vq"),
       "taef1": ("madebyollin/taef1", None, "tiny")}


def load_ae(name, device):
    repo, sub, kind = AES[name]
    if kind == "tiny":
        from diffusers import AutoencoderTiny
        m = AutoencoderTiny.from_pretrained(repo)
    else:
        from diffusers import VQModel
        m = VQModel.from_pretrained(repo, subfolder=sub)
    return m.to(device).eval(), kind


@torch.no_grad()
def recon(m, kind, x, dtype):
    if kind == "tiny":
        return m.decode(m.encode(x.to(dtype)).latents).sample.float()
    h = m.encode(x.to(dtype)).latents
    return m.decode(h).sample.float()  # decode() quantises the latents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ae", required=True, choices=list(AES)); ap.add_argument("--device", default="cuda")
    ap.add_argument("--splits", default="train,val"); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--size", type=int, default=256); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    rows = [r for s in a.splits.split(",") for r in read_manifest(a.manifest, s) if r["label"] == 0]
    if a.limit:
        rows = rows[:a.limit]
    out = Path(a.out) / a.ae; out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in rows if not (out / recon_name(r)).exists()]
    m, kind = load_ae(a.ae, a.device)
    dtype = torch.float16 if "cuda" in a.device else torch.float32
    m = m.to(dtype)
    pool, t0, n_fallback = ThreadPoolExecutor(4), time.time(), 0
    for i in range(0, len(rows), a.bs):
        batch = rows[i:i + a.bs]
        x = torch.stack([torch.from_numpy(load_rgb(r["abspath"], a.size)).permute(2, 0, 1) for r in batch])
        x = (x.float() / 127.5 - 1).to(a.device)
        y = recon(m, kind, x, dtype)
        if not torch.isfinite(y).all():  # fp16 overflow: redo this batch in fp32
            n_fallback += 1
            y = recon(m.float(), kind, x, torch.float32); m = m.to(dtype)
        y = ((y.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        for r, im in zip(batch, y):
            pool.submit(Image.fromarray(np.ascontiguousarray(im)).save, out / recon_name(r))
        if i // a.bs % 100 == 0:
            print(f"[{a.ae}] {i + len(batch)}/{len(rows)} in {time.time() - t0:.0f}s", flush=True)
    pool.shutdown(wait=True)
    print(f"[{a.ae}] done: {len(rows)} reconstructions in {time.time() - t0:.0f}s (fp32 fallbacks: {n_fallback})")


if __name__ == "__main__":
    main()
