#!/usr/bin/env python3
"""Acquisition audit: can the hand be predicted without modelling the shape of the handwriting?

Reads metadata/acquisition_features.csv and evaluates three feature sets on the six shared paragraphs of the 42
released writers: photo (seven grey-level statistics of the whole photograph), paper (the same statistics on paper
pixels only) and framing (printed border lines and text-block position). The framing set is also split into the printed
lines (lines), the visibility of a line (visible) and the position and size of the text block (block).
Linear SVM (C = 0.1) on standardised features,
stratified five-fold cross-validation over writers, 20 repetitions (seeds 2026-2045); a writer is called left-handed if
the mean decision value of the paragraphs is >= 0. --permutations N adds a whole-writer label-permutation test.
The permutation seeds are those of the published tests, and exact ties with the observed value are counted.
Usage: python audit_acquisition.py [--permutations 999] [--jobs 6] [--sets photo paper framing lines visible block]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEEDS = range(2026, 2046)
PERM_SEED = {"photo": 2029, "paper": 2029, "framing": 2032, "lines": 2032, "visible": 2032, "block": 2032}
META = Path(__file__).resolve().parents[1] / "metadata"


def repeated_ba(X, w, writers, labels):
    y = pd.Series(labels, writers); yi = y.loc[w].to_numpy(); out = []
    for seed in SEEDS:
        fold = np.empty(len(writers), int)
        for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(writers, labels)):
            fold[te] = f
        fi = pd.Series(fold, writers).loc[w].to_numpy(); s = np.empty(len(w))
        for f in range(5):
            m = make_pipeline(StandardScaler(), SVC(kernel="linear", C=0.1)).fit(X[fi != f], yi[fi != f])
            s[fi == f] = m.decision_function(X[fi == f])
        out.append(balanced_accuracy_score(labels, (pd.Series(s).groupby(w).mean().loc[writers] >= 0).astype(int)))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--permutations", type=int, default=0); ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--sets", nargs="+", default=list(PERM_SEED), choices=list(PERM_SEED))
    a = ap.parse_args()
    d = pd.read_csv(META / "acquisition_features.csv"); d = d[(d.paragraph_number <= 6) & (d.release_set == "main")]
    w = d.writer_id.to_numpy(); writers = np.array(sorted(set(w))); labels = d.groupby("writer_id").label.first().loc[writers].to_numpy()
    cols = {"photo": [c for c in d if c.startswith("photo_")], "paper": [c for c in d if c.startswith("paper_")]}
    cols["framing"] = [c for c in d.columns[d.columns.get_loc("ruled_h"):]]
    cols["block"] = [c for c in cols["framing"] if c.startswith("block_")]
    cols["lines"] = [c for c in cols["framing"] if c not in cols["block"]]; cols["visible"] = ["has_ruled"]
    for k in a.sets:
        c = cols[k]; rng = np.random.default_rng(PERM_SEED[k]); perms = [rng.permutation(labels) for _ in range(a.permutations)]
        X = d[c].to_numpy(float); ba = repeated_ba(X, w, writers, labels); msg = f"{k:8s} features {len(c):2d}  writer BA {100 * ba.mean():.1f} (s.d. {100 * ba.std(ddof=1):.1f})"
        if perms:
            null = np.array(Parallel(a.jobs)(delayed(repeated_ba)(X, w, writers, p) for p in perms)).mean(1)
            msg += f"  p = {(np.sum(null >= ba.mean() - 1e-12) + 1) / (len(perms) + 1):.3f}"
        print(msg, flush=True)


if __name__ == "__main__":
    main()
