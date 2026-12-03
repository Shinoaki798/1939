"""RQ1 figure from reports/rq1/rq1.json and rq1_items.csv (src.eval.probes).

Left: class gap Δ_c (bits; term minus control in the same post-cutoff frame) per model, bars = bootstrap 95 % CI over
terms. Right: Δ_term of every term for the Transformer, by class, with the class mean.

    python scripts/make_rq1_figure.py --out reports/figures/rq1_class_gaps      # .pdf and .png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from make_baselines_figure import GRID, INK, MAIN, MUTED, RUNS, SURFACE  # noqa: E402

CLASSES = ("C1", "C2", "C3", "C4")
NAMES = {"C1": "C1 coinage", "C2": "C2 compositional", "C3": "C3 new sense", "C4": "C4 new association"}
COLOR = {"Transformer": MAIN[2], "GRU": RUNS[0][2], "LSTM": RUNS[1][2], "RNN": RUNS[2][2], "KN 5-gram": RUNS[3][2]}


def style(ax, title: str) -> None:
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_facecolor(SURFACE)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/figures/rq1_class_gaps")
    args = ap.parse_args()
    res = json.loads((REPO / "reports" / "rq1" / "rq1.json").read_text())
    items = pd.read_csv(REPO / "reports" / "rq1" / "rq1_items.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE, gridspec_kw={"width_ratios": [55, 45]})
    ax = axes[0]
    models = list(res["models"])
    w = 0.8 / len(models)
    for j, name in enumerate(models):
        cl = res["models"][name]["classes"]
        x = np.arange(len(CLASSES)) - 0.4 + w * (j + 0.5)
        y = [cl[c]["delta"] for c in CLASSES]
        lo = [cl[c]["delta"] - cl[c]["ci"][0] for c in CLASSES]
        hi = [cl[c]["ci"][1] - cl[c]["delta"] for c in CLASSES]
        ax.errorbar(x, y, yerr=[lo, hi], fmt="o", ms=5, color=COLOR.get(name, INK), capsize=2, lw=1.2, label=name)
    ax.set_xticks(range(len(CLASSES)), [NAMES[c] for c in CLASSES], fontsize=9, color=INK)
    ax.set_ylabel("Δ (bits): term minus control", color=MUTED, fontsize=9)
    ax.legend(fontsize=8, frameon=False, labelcolor=INK, loc="upper right")
    style(ax, "Anachronism gap by class (95 % CI over terms)")
    ax = axes[1]
    base = res["base"]
    d = items[items["model"] == base].groupby(["class", "term"])["delta"].mean().reset_index()
    rng = np.random.default_rng(0)
    for i, c in enumerate(CLASSES):
        v = d.loc[d["class"] == c, "delta"].to_numpy()
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=14, color=COLOR[base], alpha=0.6, lw=0)
        ax.plot([i - 0.28, i + 0.28], [v.mean()] * 2, color=INK, lw=2)
    for c in CLASSES:                              # label the two most extreme terms of each class
        g = d[d["class"] == c].sort_values("delta")
        for _, r in pd.concat([g.head(1), g.tail(1)]).iterrows():
            ax.annotate(r["term"], (CLASSES.index(c) + 0.2, r["delta"]), fontsize=7, color=MUTED, va="center")
    ax.set_xticks(range(len(CLASSES)), list(CLASSES), fontsize=9, color=INK)
    style(ax, f"{base}: every term (mean over 10 frames)")
    fig.tight_layout()
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE)
    print(f"-> {out}.pdf/.png")


if __name__ == "__main__":
    main()
