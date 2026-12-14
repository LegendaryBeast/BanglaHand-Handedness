#!/usr/bin/env python3
"""Post hoc scale check: HC-183 on the line-free text block placed on a standardised canvas.

Same steps as run_layout_check.job for hc183_textblock (768-px ink of the photo, printed lines removed, cropped to
the text box); the crop is then resized to a fixed width (STD_W px, aspect kept, area interpolation, threshold 0.5)
and padded by PAD px on every side, so the original position, scale and padding of the writing cannot enter.
Checks that the unstandardised crop reproduces the saved hc183_textblock exactly.
Writes <dev>/features/hc183_standardised.npz (keys image_id, hc183_std, crop_w, crop_h).
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
STD_W, PAD = 714, 8                                  # median text-block width at 768 px; fixed padding


def job(rel):
    import cv2
    cv2.setNumThreads(1)
    from PIL import Image
    import run_layout_check as lc
    a = lc.load(rel); ink, _ = lc.ink_of(a); Wd = a.shape[1]
    lines, _ = lc.ruled_lines(a); bx = lc.text_box(ink & ~lines)
    with Image.open(ROOT / "dataset" / rel) as im:
        g = im.convert("L").copy()
    ink768 = lc.image_to_ink(g) > 0
    lm = np.asarray(Image.fromarray(lines.astype(np.uint8) * 255).resize(ink768.shape[::-1], Image.Resampling.BILINEAR)) > 0
    s = ink768.shape[1] / Wd; r0, r1, c0, c1 = (int(round(v * s)) for v in bx)
    crop = (ink768 & ~lm)[r0:r1, c0:c1].astype(np.float32)
    h = max(1, round(crop.shape[0] * STD_W / crop.shape[1]))
    std = (cv2.resize(crop, (STD_W, h), interpolation=cv2.INTER_AREA) >= 0.5).astype(np.float32)
    std = np.pad(std, PAD)
    return lc.ink_features(crop), lc.ink_features(std), crop.shape[1], crop.shape[0]


def main():
    dev = ROOT / "results/ijdar_dev_2026-11-12"
    meta = pd.read_csv(ROOT / "dataset/metadata/images.csv")
    with ProcessPoolExecutor(7) as ex:
        res = list(ex.map(job, meta.relative_path, chunksize=2))
    orig = np.array([r[0] for r in res]); std = np.array([r[1] for r in res])
    z = np.load(dev / "features/layout.npz", allow_pickle=True)
    assert list(z["image_id"]) == list(meta.image_id)
    print("reproduces saved hc183_textblock: max abs diff", float(np.abs(orig - z["hc183_textblock"]).max()), flush=True)
    np.savez_compressed(dev / "features/hc183_standardised.npz", image_id=meta.image_id.to_numpy(), hc183_std=std,
                        crop_w=np.array([r[2] for r in res]), crop_h=np.array([r[3] for r in res]))


if __name__ == "__main__":
    main()
