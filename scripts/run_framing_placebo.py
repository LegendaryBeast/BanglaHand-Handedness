#!/usr/bin/env python3
"""Post hoc: does the drop of line-free HC-183 under the framing adjustment reflect page placement or over-adjustment?

1. Placebo covariates. Each writer receives the covariate rows (framing measures; ink density + photo intensity; or
   both) of another writer of the same hand, paragraph by paragraph (random derangement within each class). The
   placebo keeps the class-conditional distribution of the covariates, and hence their association with handedness,
   but has no physical link to the image being classified. The adjustment pipeline is unchanged
   (run_posthoc_confound_analyses.cv_A: fold-wise linear residualisation, linear SVM C = 0.1, condition A, 20 seeds).
   If placebo covariates lower HC-183 as much as the real ones, the loss is what any adjustment for a
   label-associated covariate costs, not evidence that HC-183 reads page placement.
2. Writer-level agreement. Out-of-fold writer margins (mean over the 20 seeds) of line-free HC-183 and of the
   framing-only classifier: Spearman correlation within each hand, and HC-183 accuracy on the writers that the
   framing classifier gets wrong.
Writes <dev>/framing_placebo/{placebo_draws.csv, summary.json, writer_margins.csv}.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_final_experiments as rf  # noqa: E402
import run_layout_check as lc  # noqa: E402
import run_posthoc_confound_analyses as pc  # noqa: E402


def derange_within_class(writers, labels, rng):
    """Map each writer to a different writer of the same class."""
    m = {}
    for c in np.unique(labels):
        ws = np.array([u for u, l in zip(writers, labels) if l == c])
        while True:
            p = rng.permutation(len(ws))
            if np.all(p != np.arange(len(ws))):
                break
        m.update(dict(zip(ws, ws[p])))
    return m


def placebo(cov, w, para, mapping):
    idx = {(u, k): i for i, (u, k) in enumerate(zip(w, para))}
    return np.array([cov[idx[(mapping[u], k)]] for u, k in zip(w, para)])


def mean_ba(X, D, cov):
    return float(np.mean([pc.cv_A(X, D.y, D.w, D.para, s, None, cov) for s in rf.SEEDS]))


def writer_margins(X, D):
    """Out-of-fold mean SVM margin per writer (condition A), averaged over the 20 seeds."""
    keep = D.para <= 6
    wr = np.array(sorted(set(D.w[keep]))); wl = np.array([D.y[D.w == u][0] for u in wr])
    out = []
    for s in rf.SEEDS:
        fold = dict(zip(wr, rf.writer_folds(wr, wl, s))); fw = np.array([fold.get(u, -1) for u in D.w])
        sc = np.full(len(D.w), np.nan)
        for f in range(5):
            tr, te = keep & (fw != f), keep & (fw == f)
            m = rf.estimator("svm"); m.fit(X[tr], D.y[tr]); sc[te] = m.decision_function(X[te])
        out.append(pd.Series(sc[keep]).groupby(D.w[keep]).mean())
    return pd.concat(out, axis=1).mean(axis=1), pd.Series(wl, wr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="results/final42_2026-10-19")
    ap.add_argument("--dev", default="results/ijdar_dev_2026-11-12")
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(); dev = ROOT / a.dev; out = dev / "framing_placebo"; out.mkdir(exist_ok=True)
    D = rf.Data(ROOT / a.base)
    z = np.load(dev / "features/layout.npz", allow_pickle=True)
    assert list(z["image_id"]) == list(D.meta.image_id)
    names = list(z["names"]); L = pd.DataFrame(z["layout"], columns=names)
    imp = lambda X: np.where(np.isfinite(X), X, np.nanmedian(X, 0))
    fr = imp(L[lc.FRAMING].to_numpy())
    inkphoto = np.column_stack([D.desc.ink_density.to_numpy(), D.X["global_intensity"]])
    X = z["hc183_textblock"].astype(float)
    sets = {"framing": fr, "ink+photo": inkphoto, "ink+photo+framing": np.column_stack([inkphoto, fr])}

    real = {k: mean_ba(X, D, c) for k, c in sets.items()}
    print("real adjustments:", {k: round(100 * v, 1) for k, v in real.items()}, flush=True)
    writers = np.array(sorted(set(D.w))); labels = np.array([D.y[D.w == u][0] for u in writers])
    rng = np.random.default_rng(20261214); maps = [derange_within_class(writers, labels, rng) for _ in range(a.draws)]
    jobs = [(k, d) for k in sets for d in range(a.draws)]
    vals = Parallel(a.jobs)(delayed(mean_ba)(X, D, placebo(sets[k], D.w, D.para, maps[d])) for k, d in jobs)
    P = pd.DataFrame([dict(covariates=k, draw=d, adjusted_ba=v) for (k, d), v in zip(jobs, vals)])
    P.to_csv(out / "placebo_draws.csv", index=False)

    hc, lab = writer_margins(X, D); fm, _ = writer_margins(fr, D)
    W = pd.DataFrame(dict(label=lab, hc183_lf=hc, framing=fm)); W.to_csv(out / "writer_margins.csv")
    rho = {c: spearmanr(W[W.label == c].hc183_lf, W[W.label == c].framing) for c in (0, 1)}
    fr_ok = (W.framing >= 0).astype(int) == W.label; hc_ok = (W.hc183_lf >= 0).astype(int) == W.label
    summ = dict(
        status="post hoc",
        hc183_lf_unadjusted=mean_ba(X, D, None),
        real=real,
        placebo={k: dict(mean=float(g.adjusted_ba.mean()), q05=float(g.adjusted_ba.quantile(.05)),
                         q95=float(g.adjusted_ba.quantile(.95)), share_le_real=float((g.adjusted_ba <= real[k]).mean()))
                 for k, g in P.groupby("covariates")},
        writer_spearman_within_class={("right" if c == 0 else "left"): dict(rho=float(r.statistic), p=float(r.pvalue)) for c, r in rho.items()},
        framing_wrong_writers=int((~fr_ok).sum()),
        hc183_correct_on_framing_wrong=int((hc_ok & ~fr_ok).sum()),
        hc183_correct_on_framing_right=int((hc_ok & fr_ok).sum()), framing_right_writers=int(fr_ok.sum()),
        draws=a.draws, seed=20261214)
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
