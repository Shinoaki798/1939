"""Per-year English bpb with OCR quality regressed out (reports/ocr_covariate/<run>.json, src.eval.ocr_covariate).

Left: every model's OCR-adjusted curve (solid, band = bootstrap 95 % CI over documents) over its raw curve (dashed).
Right: the byte-weighted mean OCR scores of the held-out documents by year, i.e. what the adjustment corrects for.

    python scripts/make_ocr_figure.py --out reports/figures/ocr_adjusted_bpb_by_year     # .pdf and .png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from make_baselines_figure import CUTOFF, GRID, INK, MAIN, MUTED, RUNS, SURFACE, spread  # noqa: E402


def style(ax, title: str) -> None:
    ax.axvline(CUTOFF, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("publication year", color=MUTED, fontsize=9)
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
    ap.add_argument("--out", default="reports/figures/ocr_adjusted_bpb_by_year")
    ap.add_argument("--variant", default="ocr")
    args = ap.parse_args()
    runs = [MAIN] + RUNS
    data = {run: json.loads((REPO / "reports" / "ocr_covariate" / f"{run}.json").read_text())["en"] for run, _, _ in runs}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE, gridspec_kw={"width_ratios": [64, 36]})
    ax = axes[0]
    ends = []
    for run, label, color in runs:
        raw = data[run]["years"]
        adj = data[run]["variants"][args.variant]["years"]
        x = [r["year"] for r in adj]
        ax.plot([r["year"] for r in raw], [r["bpb"] for r in raw], color=color, lw=1, ls=(0, (2, 2)), alpha=0.8)
        ax.fill_between(x, [r["ci_lo"] for r in adj], [r["ci_hi"] for r in adj], color=color, alpha=0.18, lw=0)
        ax.plot(x, [r["adjusted"] for r in adj], color=color, lw=2, solid_capstyle="round")
        ends.append((x[-1], adj[-1]["adjusted"], label))
    lo, hi = ax.get_ylim()
    for (x, _, label), y in zip(ends, spread([e[1] for e in ends], 0.055 * (hi - lo))):
        ax.annotate(label, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.text(CUTOFF + 0.6, hi - 0.02 * (hi - lo), "cutoff\n1939-06-30", va="top", fontsize=8, color=MUTED)
    ax.plot([], [], color=MUTED, lw=2, label="OCR-adjusted (95 % CI)")
    ax.plot([], [], color=MUTED, lw=1, ls=(0, (2, 2)), label="raw")
    ax.legend(loc="upper left", fontsize=8, frameon=False, labelcolor=INK)
    ax.set_xlim(1899, 1962)
    ax.set_ylabel("bits per byte", color=MUTED, fontsize=9)
    style(ax, "English held-out bpb, OCR quality regressed out")
    ax = axes[1]
    yrs = data[MAIN[0]]["years"]
    x = [r["year"] for r in yrs]
    for key, label, color in (("ocr_hit", "lexicon hit rate", "#2a78d6"), ("ocr_word_share", "word-like share", "#eb6834")):
        ax.plot(x, [r[key] for r in yrs], color=color, lw=2, label=label)
    ax.legend(loc="lower left", fontsize=8, frameon=False, labelcolor=INK)
    ax.set_xlim(1899, 1956)
    style(ax, "OCR quality of those documents")
    fig.tight_layout()
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE)
    print(f"-> {out}.pdf/.png")


if __name__ == "__main__":
    main()
