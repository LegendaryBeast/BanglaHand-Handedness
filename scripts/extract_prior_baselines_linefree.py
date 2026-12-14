#!/usr/bin/env python3
"""The five earlier-work baselines of extract_prior_baselines.py, recomputed on the line-free text blocks (IJDAR).

Identical input to the line-free HC-183 and STROKE analyses: run_lineless_embeddings.lineless_gray (printed lines
and everything outside the text block painted with the local paper estimate). Feature code, parameters and the
text-block crop are those of extract_prior_baselines.py; only the input image differs. No deskewing.
Writes <dev>/features/baselines_linefree.npz (same keys as baselines.npz).
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def job(rel):
    import cv2
    cv2.setNumThreads(1)
    import extract_prior_baselines as pb
    import run_lineless_embeddings as le
    import stroke_features as sf
    gray = le.lineless_gray(rel)
    ink, box = sf.ink_mask(gray, return_box=True)
    ed, eh, cc = pb.contour_baselines(ink)
    hg, lbp = pb.texture_baselines(pb.grey_block(gray, box))
    return dict(edge_direction=ed, edge_hinge=eh, chain_code=cc, hog_glbp=hg, lbp=lbp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="results/ijdar_dev_2026-11-12/features")
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args(); out = ROOT / a.output
    meta = pd.read_csv(ROOT / "dataset/metadata/images.csv")
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(job, meta.relative_path, chunksize=2))
    arrays = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
    np.savez_compressed(out / "baselines_linefree.npz", image_id=meta.image_id.to_numpy(), **arrays)
    (out / "baselines_linefree_provenance.json").write_text(json.dumps(
        {"input": "run_lineless_embeddings.lineless_gray", "dims": {k: v.shape[1] for k, v in arrays.items()}}, indent=2))
    print({k: v.shape for k, v in arrays.items()})


if __name__ == "__main__":
    main()
