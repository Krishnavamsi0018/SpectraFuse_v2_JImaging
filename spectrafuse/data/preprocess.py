"""MGF-Bench preprocessing: frame sampling -> face detection -> alignment/crop -> QC -> de-duplication -> manifest.

Usage (one call per source dataset; see configs/mgf_bench.yaml for the dataset registry):
    python -m spectrafuse.data.preprocess --dataset ffpp --src /data/FaceForensics++ --out /data/mgf \
        --frames 32 --size 256 --margin 1.3

Optional dependencies (installed only where preprocessing is run):
    opencv-python   video decoding
    facexlib        RetinaFace detector (Deng et al., 2020)   [fallback: facenet-pytorch MTCNN]
    face-alignment  68-point landmarks used for SBI masks
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

FIELDS = ["path", "label", "dataset", "method", "family", "split", "video_id", "identity", "frame_idx", "landmarks"]


# ------------------------------------------------------------------------- detectors (lazy)
class FaceDetector:
    def __init__(self, device: str = "cuda"):
        self.kind = None
        try:
            from facexlib.detection import init_detection_model
            self.net = init_detection_model("retinaface_resnet50", half=False, device=device)
            self.kind = "retinaface"
        except Exception:
            from facenet_pytorch import MTCNN
            self.net = MTCNN(keep_all=True, device=device)
            self.kind = "mtcnn"
        try:
            import face_alignment
            self.fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device=device)
        except Exception:
            self.fa = None

    def largest_face(self, rgb: np.ndarray) -> tuple[np.ndarray, float] | None:
        """Return ([x1,y1,x2,y2], score) of the largest face, or None."""
        import torch
        with torch.inference_mode():
            return self._largest_face(rgb)

    def _largest_face(self, rgb: np.ndarray) -> tuple[np.ndarray, float] | None:
        if self.kind == "retinaface":
            dets = self.net.detect_faces(np.ascontiguousarray(rgb[:, :, ::-1]), 0.9)  # BGR input
            if len(dets) == 0:
                return None
            boxes, scores = dets[:, :4], dets[:, 4]
        else:
            boxes, scores = self.net.detect(Image.fromarray(rgb))
            if boxes is None:
                return None
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        j = int(np.argmax(areas))
        return boxes[j], float(scores[j])

    def landmarks(self, rgb: np.ndarray, box: np.ndarray) -> np.ndarray | None:
        if self.fa is None:
            return None
        import torch
        try:  # recent face-alignment builds compile the model; run without autograd
            with torch.inference_mode():
                lm = self.fa.get_landmarks(rgb, detected_faces=[np.asarray(box, dtype=np.float32).tolist()])
        except Exception as e:  # landmarks are optional: SBI falls back to an elliptical face mask
            if not getattr(self, "_lm_warned", False):
                print(f"[preprocess] landmark extraction failed ({e}); continuing without landmarks", flush=True)
                self._lm_warned = True
            return None
        return None if not lm else np.asarray(lm[0])


# ------------------------------------------------------------------------- helpers
def sample_frames(video: Path, n: int) -> list[tuple[int, np.ndarray]]:
    import cv2
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = np.linspace(0, max(total - 1, 0), num=min(n, max(total, 1))).astype(int)
    out = []
    for k in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
        ok, fr = cap.read()
        if ok:
            out.append((int(k), fr[:, :, ::-1].copy()))
    cap.release()
    return out


def square_crop(rgb: np.ndarray, box: np.ndarray, margin: float, size: int) -> tuple[np.ndarray, np.ndarray]:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = max(x2 - x1, y2 - y1) * margin
    l, t = int(round(cx - s / 2)), int(round(cy - s / 2))
    r, b = l + int(round(s)), t + int(round(s))
    H, W = rgb.shape[:2]
    pad = max(0, -l, -t, r - W, b - H)
    if pad:
        rgb = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        l, t, r, b = l + pad, t + pad, r + pad, b + pad
    crop = Image.fromarray(rgb[t:b, l:r]).resize((size, size), Image.BICUBIC)
    scale = size / max(r - l, 1)
    offset = np.array([l - pad, t - pad], np.float32)
    return np.asarray(crop), np.array([scale, *offset], np.float32)


def dhash(img: np.ndarray, k: int = 8) -> int:
    g = np.asarray(Image.fromarray(img).convert("L").resize((k + 1, k), Image.BILINEAR), np.int16)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def laplacian_var(img: np.ndarray) -> float:
    g = np.asarray(Image.fromarray(img).convert("L"), np.float32)
    lap = g[1:-1, 1:-1] * -4 + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


# ------------------------------------------------------------------------- main routine
def process_items(items: list[dict], out_dir: Path, det: FaceDetector, frames: int, size: int, margin: float,
                  min_face: int = 64, min_sharp: float = 15.0, dedup_hamming: int = 4) -> list[dict]:
    """items: dicts with keys src (video or image path) + manifest metadata. Returns manifest rows."""
    rows, seen = [], {}
    for it in items:
        src = Path(it["src"])
        is_video = src.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}
        frames_ = sample_frames(src, frames) if is_video else [(0, np.asarray(Image.open(src).convert("RGB")))]
        for k, rgb in frames_:
            if it.get("cropped"):  # already a face crop (e.g. WildDeepfake): only resize
                crop = np.asarray(Image.fromarray(rgb).resize((size, size), Image.BICUBIC))
                rel = Path(it["dataset"]) / it["split"] / it["method"] / f"{Path(it['video_id']).as_posix().replace('/', '_')}_{Path(src).stem}.png"
                (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(crop).save(out_dir / rel)
                rows.append({**{f: it.get(f, "") for f in FIELDS}, "path": str(rel).replace("\\", "/"),
                             "frame_idx": it.get("frame_idx", k), "landmarks": ""})
                continue
            fb = det.largest_face(rgb)
            if fb is None:
                continue
            box, score = fb
            if min(box[2] - box[0], box[3] - box[1]) < min_face:
                continue  # quality control: tiny faces
            crop, tf = square_crop(rgb, box, margin, size)
            if laplacian_var(crop) < min_sharp:
                continue  # quality control: blank / extremely blurred crops
            h = dhash(crop)
            key = (it["dataset"], it["split"], it["method"])
            if any(bin(h ^ o).count("1") <= dedup_hamming for o in seen.get(key, [])[-64:]):
                continue  # near-duplicate consecutive frames
            seen.setdefault(key, []).append(h)
            rel = Path(it["dataset"]) / it["split"] / it["method"] / f"{it['video_id']}_{k:05d}.png"
            (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(crop).save(out_dir / rel)
            lm_path = ""
            lm = det.landmarks(rgb, box) if int(it["label"]) == 0 else None  # landmarks only needed for SBI on reals
            if lm is not None:
                lm_c = (lm - tf[1:]) * tf[0]
                lm_path = str((out_dir / rel).with_suffix(".npy"))
                np.save(lm_path, lm_c.astype(np.float32))
            rows.append({**{f: it.get(f, "") for f in FIELDS}, "path": str(rel).replace("\\", "/"),
                         "frame_idx": k, "landmarks": lm_path})
    return rows


def write_manifest(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True, help="JSON list produced by tools/list_<dataset>.py "
                                                     "(src + label/dataset/method/family/split/video_id/identity)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--margin", type=float, default=1.3)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    items = json.load(open(a.items, encoding="utf-8"))
    out = Path(a.out)
    det = None if all(it.get("cropped") for it in items) else FaceDetector(a.device)
    rows = process_items(items, out, det, a.frames, a.size, a.margin)
    name = Path(a.items).stem
    write_manifest(rows, out / f"{name}.csv")
    print(f"wrote {len(rows)} rows -> {out / f'{name}.csv'}")


if __name__ == "__main__":
    main()
