"""Grain metrics for every PNG in a folder, and PSNR of each against a reference label.

hf_rms: RMS of the image minus a 3x3 box blur (per-pixel high-frequency energy, 0-255 scale).
flat_floor: 10th percentile of the 8x8-block std of the luma (noise left in the flattest areas).
usage: grain.py DIR REF_LABEL
"""
import glob, json, os, sys

import numpy as np
from PIL import Image, ImageFilter


def luma(a):
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def metrics(path):
    im = Image.open(path).convert("RGB")
    a = np.asarray(im, dtype=np.float64)
    b = np.asarray(im.filter(ImageFilter.BoxBlur(1)), dtype=np.float64)
    y = luma(a)
    h, w = (y.shape[0] // 8) * 8, (y.shape[1] // 8) * 8
    blocks = y[:h, :w].reshape(h // 8, 8, w // 8, 8).std(axis=(1, 3))
    return a, dict(size=f"{im.width}x{im.height}", hf_rms=round(float(np.sqrt(((a - b) ** 2).mean())), 3),
                   flat_floor=round(float(np.percentile(blocks, 10)), 3))


def psnr(x, y):
    if x.shape != y.shape:
        return None
    mse = ((x - y) ** 2).mean()
    return round(float(10 * np.log10(255 ** 2 / mse)), 2) if mse > 0 else float("inf")


d, ref = sys.argv[1], sys.argv[2]
imgs = {os.path.basename(p)[:-4]: p for p in sorted(glob.glob(os.path.join(d, "*.png")))}
arr, rows = {}, {}
for k, p in imgs.items():
    arr[k], rows[k] = metrics(p)
for k in rows:
    if ref in arr and k != ref:
        rows[k][f"psnr_vs_{ref}"] = psnr(arr[k], arr[ref])
json.dump(rows, open(os.path.join(d, "grain.json"), "w"), indent=1)
for k, r in rows.items():
    print(f"{k:32s} {json.dumps(r)}")
