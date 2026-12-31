#!/usr/bin/env python3
"""Image measures of the BanglaHand data article (curation, Figure 2, acquisition audit).

handwriting_measures  ink pixel fraction, mean stroke width, slant of near-vertical strokes (Figure 2)
intensity_controls    seven grey-level statistics of the whole photograph and of the paper pixels only
text_block            bounding box of the handwriting and the printed border lines of the sheet
framing_measures      13 numbers that describe the printed lines and the position and size of the text block

Every function takes an upright grey image (PIL, mode "L"). Needs numpy, scipy, scikit-image, opencv-python, pillow.
"""
import cv2
import numpy as np
import scipy.ndimage as ndi
from PIL import Image
from skimage.morphology import remove_small_objects, skeletonize

W = 1536                                             # working width in pixels; released photographs are 4080 wide
FRAMING = ["ruled_h", "ruled_v", "has_ruled", "line_left", "line_right", "line_top", "line_bottom", "line_dist",
           "line_ink_share", "block_cx", "block_cy", "block_w", "block_h"]
STATS = ["mean", "sd", "q05", "q25", "q50", "q75", "q95"]


def resized(gray, width):
    return np.asarray(gray.resize((width, max(32, round(width * gray.height / gray.width))), Image.Resampling.LANCZOS), np.float32)


def handwriting_measures(gray):
    """Ink: darker than the local paper level by > 17 grey levels (Gaussian paper estimate, sigma 34 px at 1,536 px).
    Stroke width: twice the mean distance from the medial axis (skeleton) of the ink to the nearest non-ink pixel."""
    a = resized(gray, W)
    shade = ndi.gaussian_filter(a, 17 * W / 768)
    ink = (shade - a > 17) & (shade > 120) & (a < 205)
    ink[:8] = ink[-8:] = False; ink[:, :8] = ink[:, -8:] = False
    ink = ndi.binary_opening(ink, np.ones((3, 3)))
    gy, gx = np.gradient(ndi.gaussian_filter(ink.astype(np.float32), 1.0)); mag = np.hypot(gx, gy)
    stroke = ((np.arctan2(gy, gx) + np.pi) % np.pi + np.pi / 2) % np.pi
    near = (np.abs(stroke - np.pi / 2) < np.deg2rad(30)) & (mag > np.quantile(mag[mag > 0], 0.5))
    sk = skeletonize(ink); dist = ndi.distance_transform_edt(ink)
    return dict(ink_fraction=float(ink.mean()), stroke_width_px1536=float(2 * np.mean(dist[sk])),
                slant_deg=float(np.degrees(np.average(np.pi / 2 - stroke[near], weights=mag[near]))))


def ink768(gray):
    a = resized(gray, 768)
    shade = ndi.gaussian_filter(a, 17)
    ink = (shade - a > 17) & (shade > 120) & (a < 205)
    ink[:4] = ink[-4:] = False; ink[:, :4] = ink[:, -4:] = False
    return ndi.binary_opening(ink, np.ones((2, 2)))


def _stats(v):
    return [float(v.mean()), float(v.std()), *map(float, np.quantile(v, [.05, .25, .5, .75, .95]))]


def intensity_controls(gray):
    """Whole photograph and paper only (ink dilated by three pixels is masked out), at a width of 768 pixels."""
    g = np.asarray(gray.resize((768, max(32, round(768 * gray.height / gray.width))), Image.Resampling.LANCZOS), float)
    paper = g[~ndi.binary_dilation(ink768(gray), iterations=3)]
    return {**{f"photo_{n}": v for n, v in zip(STATS, _stats(g))}, **{f"paper_{n}": v for n, v in zip(STATS, _stats(paper))}}


def _page(gray):
    a = np.asarray(gray.resize((W, round(W * gray.height / gray.width)), Image.Resampling.LANCZOS), np.float32)
    shade = ndi.gaussian_filter(a, 17 * W / 768)
    ink = (shade - a > 17) & (shade > 120) & (a < 205)
    ink[:8] = ink[-8:] = False; ink[:, :8] = ink[:, -8:] = False
    return a, remove_small_objects(ndi.binary_opening(ink, np.ones((2, 2))), 12)


def printed_lines(a):
    """Printed border lines: straight dark ridges at least 30% of the width or height long, within 10 degrees."""
    H, Wd = a.shape
    ridge = ndi.gaussian_filter(a, 5) - ndi.gaussian_filter(a, 1)
    segs = cv2.HoughLinesP((ridge > 3).astype(np.uint8) * 255, 1, np.pi / 720, threshold=200,
                           minLineLength=int(0.30 * Wd), maxLineGap=12)
    mask = np.zeros((H, Wd), np.uint8); hor, ver = [], []
    for x1, y1, x2, y2 in ([] if segs is None else segs.reshape(-1, 4)):
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(ang) < 10:
            hor.append((y1 + y2) / 2)
        elif abs(abs(ang) - 90) < 10 and abs(y2 - y1) >= 0.30 * H:
            ver.append((x1 + x2) / 2)
        else:
            continue
        cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 1, 9)
    return mask.astype(bool), hor, ver


def text_block(gray):
    """Box (left, top, right, bottom) of the handwriting at a width of 1,536 px, printed lines ignored; line positions."""
    a, ink = _page(gray); lines, hor, ver = printed_lines(a); t = ink & ~lines
    rows, cols = np.flatnonzero(t.mean(1) > 0.01), np.flatnonzero(t.mean(0) > 0.005)
    r0, r1 = np.percentile(rows, [0.5, 99.5]).astype(int); c0, c1 = np.percentile(cols, [0.5, 99.5]).astype(int)
    H, Wd = a.shape
    return (max(0, c0 - 10), max(0, r0 - 10), min(Wd, c1 + 10), min(H, r1 + 10)), hor, ver, lines, (H, Wd)


def framing_measures(gray, block=None):
    (x0, y0, x1, y1), hor, ver, lines, (H, Wd) = block or text_block(gray)
    ink = ink768(gray)
    lm = np.asarray(Image.fromarray(lines.astype(np.uint8) * 255).resize(ink.shape[::-1], Image.Resampling.BILINEAR)) > 0
    v = [len(hor), len(ver), float(len(hor) + len(ver) > 0), float(any(x < x0 + 0.02 * Wd for x in ver)),
         float(any(x > x1 - 0.02 * Wd for x in ver)), float(any(y < y0 + 0.02 * H for y in hor)),
         float(any(y > y1 - 0.02 * H for y in hor)),
         min([abs(x - x0) for x in ver] + [abs(x - x1) for x in ver], default=Wd) / Wd,
         float((ink & lm).sum() / max(1, ink.sum())), (x0 + x1) / 2 / Wd, (y0 + y1) / 2 / H, (x1 - x0) / Wd, (y1 - y0) / H]
    return dict(zip(FRAMING, map(float, v)))
