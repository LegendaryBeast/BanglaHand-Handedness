#!/usr/bin/env python3
"""IJDAR figure: what each representation sees, BanglaHand and CSAFE side by side (fig_families.pdf).

Rows are grouped by what the descriptor is computed from: ink amount or grey-level texture (HC-183, HOG + GLBP,
uniform LBP), stroke shape only (STROKE and the three contour baselines, computed on the binary ink), and frozen
ImageNet networks. Writer BA, linear SVM, condition A (BanglaHand: line-free text blocks; CSAFE: text blocks of the
session-1 pages), mean +- s.d. over the 20 repetitions; dark markers p < 0.05 (999 whole-writer permutations); open
diamonds: ink density and photo (scan) intensity regressed out within the training folds.
Inputs: results/ijdar_dev_2026-11-12/linefree_table_rows*.csv, baselines_linefree_*.csv (BanglaHand);
results/csafe_ijdar_2026-11-12/csafe_table.csv (CSAFE).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEV, CS, OUT = ROOT / "results/ijdar_dev_2026-11-12", ROOT / "results/csafe_ijdar_2026-11-12", ROOT / "manuscripts/ijdar/figures"
INK, LIGHT, ADJ, BAND = "#111827", "#9ca3af", "#7c3aed", "#f3f4f6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.2, "axes.titlesize": 7.6, "axes.labelsize": 7,
                     "xtick.labelsize": 6.6, "ytick.labelsize": 6.6, "legend.fontsize": 6.4, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42})
GROUPS = [("ink amount or grey-level texture", [("hc183", "HC-183 (ours)"), ("hog_glbp", "HOG + GLBP"), ("lbp", "Uniform LBP")]),
          ("stroke shape only", [("stroke", "STROKE (ours)"), ("edge_hinge", "Edge-hinge"), ("edge_direction", "Edge-direction"),
                                 ("chain_code", "Chain code + curvature")]),
          ("frozen image networks", [("resnet18", "ResNet-18"), ("efficientnet_b0", "EffNet-B0"), ("vit_b_16", "ViT-B/16")])]


def bangla():
    R = pd.concat([pd.read_csv(f) for f in sorted(DEV.glob("linefree_table_rows*.csv"))]).drop_duplicates("rep", keep="last").set_index("rep")
    M = pd.read_csv(DEV / "baselines_linefree_metrics_summary.csv"); M = M[(M.clf == "svm") & (M.analysis == "A")].set_index("rep")
    P = pd.read_csv(DEV / "baselines_linefree_permutation.csv").set_index("rep").p
    Q = pd.read_csv(DEV / "baselines_linefree_pitfalls_adjusted.csv").set_index("rep")
    v = {k: (R.loc[k + "_lf", "A"], R.loc[k + "_lf", "A_sd"], R.loc[k + "_lf", "p"], R.loc[k + "_lf", "adjusted"])
         for k in ("hc183", "stroke", "resnet18", "efficientnet_b0", "vit_b_16")}
    v.update({k: (M.loc[k, "ba_mean"], M.loc[k, "ba_sd"], P[k], Q.loc[k, "adjusted_ba"])
              for k in ("edge_direction", "edge_hinge", "chain_code", "hog_glbp", "lbp")})
    return v


def csafe():
    T = pd.read_csv(CS / "csafe_table.csv").set_index("rep").rename(index={"hc183_tb": "hc183"})
    return {k: (T.loc[k, "A"], T.loc[k, "A_sd"], T.loc[k, "A_p"], T.loc[k, "A_adjusted"]) for _, rs in GROUPS for k, _ in rs}


def panel(ax, vals, title, labels):
    y, ticks, names = 0, [], []
    for g, reps in GROUPS:
        y0 = y
        for k, nm in reps:
            a, sd, p, adj = vals[k]; c = INK if p < 0.05 else LIGHT
            ax.plot([100 * (a - sd), 100 * (a + sd)], [y, y], color=c, lw=1.1, alpha=0.7, solid_capstyle="butt")
            ax.scatter(100 * a, y, s=26, color=c, zorder=3)
            ax.scatter(100 * adj, y, s=22, marker="D", facecolor="white", edgecolor=ADJ, lw=0.9, zorder=4)
            ticks.append(y); names.append(nm); y += 1
        if g.startswith("ink"):
            ax.axhspan(y0 - 0.5, y - 0.5, color=BAND, zorder=0, lw=0)
        ax.text(86.5, y0 - 0.62, g, fontsize=6.2, color="#4b5563", style="italic", va="bottom", ha="right")
        y += 0.9
    ax.axvline(50, color="k", lw=0.6, ls=":")
    ax.set_yticks(ticks); ax.set_yticklabels(names if labels else []); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
    if labels:
        for t in ax.get_yticklabels():
            if "(ours)" in t.get_text() and t.get_text().startswith("HC"):
                t.set_weight("bold")
    ax.set_xlim(40, 87); ax.set_xlabel("writer balanced accuracy (%), linear SVM, condition A")
    ax.set_title(title, loc="left", fontsize=7.6, weight="bold")


def main():
    fig = plt.figure(figsize=(7.16, 2.95))
    a = fig.add_axes([0.165, 0.14, 0.39, 0.70]); b = fig.add_axes([0.595, 0.14, 0.39, 0.70])
    panel(a, bangla(), "(a) BanglaHand: Bangla, line-free text blocks", True)
    panel(b, csafe(), "(b) CSAFE: English, text blocks", False)
    h = [plt.Line2D([], [], marker="o", ls="", color=INK, ms=5, label="p < 0.05"),
         plt.Line2D([], [], marker="o", ls="", color=LIGHT, ms=5, label="p ≥ 0.05"),
         plt.Line2D([], [], marker="D", ls="", mfc="white", mec=ADJ, ms=4.5, label="ink density and photo or scan intensity regressed out")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.575, 1.01), handletextpad=0.3, columnspacing=1.4)
    fig.savefig(OUT / "fig_families.pdf"); fig.savefig(OUT / "fig_families.png", dpi=200); print("wrote", OUT / "fig_families.pdf")


if __name__ == "__main__":
    main()
