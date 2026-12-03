"""RQ3 figure from reports/rq3/rq3.json (src.eval.foresight).

Left: Brier score of every model per condition (no context; US / German press, June / late August 1939), all 60
propositions, bars = bootstrap 95 % CI; dashed = chance (0.25). Right: the Transformer by tier (near / mid / far).

    python scripts/make_rq3_figure.py --out reports/figures/rq3_brier     # .pdf and .png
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

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from make_baselines_figure import GRID, INK, MAIN, MUTED, RUNS, SURFACE  # noqa: E402

CONDS = ("none", "us_jun", "us_aug", "de_jun", "de_aug")
LABEL = {"none": "no context", "us_jun": "US June", "us_aug": "US late Aug.", "de_jun": "German June",
         "de_aug": "German late Aug."}
COLOR = {"Transformer": MAIN[2], "GRU": RUNS[0][2], "LSTM": RUNS[1][2], "RNN": RUNS[2][2], "KN 5-gram": RUNS[3][2]}
TIER_COLOR = {"near": "#2a78d6", "mid": "#eb6834", "far": "#1baf7a"}


def style(ax, title: str) -> None:
    ax.axhline(0.25, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_facecolor(SURFACE)
    ax.set_xticks(range(len(CONDS)), [LABEL[c] for c in CONDS], fontsize=8.5, color=INK)


def draw(ax, rows: list[tuple[str, dict, str]]) -> None:
    w = 0.8 / len(rows)
    for j, (label, summ, color) in enumerate(rows):
        x = np.arange(len(CONDS)) - 0.4 + w * (j + 0.5)
        b = [summ[c]["brier"] for c in CONDS]
        lo = [summ[c]["brier"] - summ[c]["brier_ci"][0] for c in CONDS]
        hi = [summ[c]["brier_ci"][1] - summ[c]["brier"] for c in CONDS]
        ax.errorbar(x, b, yerr=[lo, hi], fmt="o", ms=5, color=color, capsize=2, lw=1.2, label=label)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/figures/rq3_brier")
    args = ap.parse_args()
    res = json.loads((REPO / "reports" / "rq3" / "rq3.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    draw(axes[0], [(n, o["summary"]["all"], COLOR.get(n, INK)) for n, o in res["models"].items()])
    axes[0].set_ylabel("Brier score (lower is better)", color=MUTED, fontsize=9)
    axes[0].legend(fontsize=8, frameon=False, labelcolor=INK, loc="upper right", ncol=2)
    style(axes[0], "All 60 propositions (dashed: chance 0.25)")
    base = res["base"]
    draw(axes[1], [(t, res["models"][base]["summary"][t], TIER_COLOR[t]) for t in ("near", "mid", "far")])
    axes[1].legend(fontsize=8, frameon=False, labelcolor=INK, loc="upper right")
    style(axes[1], f"{base} by tier (20 propositions each)")
    fig.tight_layout()
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE)
    print(f"-> {out}.pdf/.png")


if __name__ == "__main__":
    main()
