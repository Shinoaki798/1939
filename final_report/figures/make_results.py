"""Draw final_report/figures/results.{pdf,png}: (a) held-out English bpb by year with OCR quality regressed out,
(b) RQ1 anachronism gap by class.

Reads reports/ocr_covariate/<run>.json (adjusted curve and its bootstrap CI; raw Transformer curve dashed) and
reports/rq1/rq1.json (class gaps, CI over terms). Drawn at the printed size (5.5 in): fonts >= 7.5 pt on the page.

    python final_report/figures/make_results.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RUNS = [("main_s335m", "Transformer", "#e87ba4"), ("gru_50m", "GRU", "#2a78d6"), ("lstm_50m", "LSTM", "#eb6834"),
        ("rnn_50m", "RNN", "#1baf7a"), ("ngram_kn5", "KN 5-gram", "#eda100")]
CLASSES = ("C1", "C2", "C3", "C4")
CNAME = {"C1": "C1\ncoinage", "C2": "C2\ncompound", "C3": "C3\nnew sense", "C4": "C4\nold name"}
INK, GRID = "#222222", "#e4e3df"

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "font.size": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.titlesize": 8.5, "axes.titleweight": "bold", "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "axes.linewidth": 0.6})
fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.8), gridspec_kw={"width_ratios": [1.12, 1], "wspace": 0.25})

for run, label, color in RUNS:
    en = json.loads((REPO / "reports" / "ocr_covariate" / f"{run}.json").read_text(encoding="utf-8"))["en"]
    adj = en["variants"]["ocr"]["years"]
    yrs = [r["year"] for r in adj]
    a.fill_between(yrs, [r["ci_lo"] for r in adj], [r["ci_hi"] for r in adj], color=color, alpha=0.2, lw=0)
    a.plot(yrs, [r["adjusted"] for r in adj], color=color, lw=1.2, label=label)
    if run == "main_s335m":
        a.plot([r["year"] for r in en["years"]], [r["bpb"] for r in en["years"]], color=color, lw=0.8,
               ls=(0, (2, 1.5)), label="Transformer, raw")
a.axvline(1939.5, color=INK, ls="--", lw=0.9)
a.text(1938.6, 2.08, "cutoff", fontsize=7.5, va="top", ha="right")
a.set_xlim(1899, 1956)
a.set_ylim(1.0, 2.15)
a.set_xlabel("publication year of the held-out article")
a.set_ylabel("bits per byte")
a.set_title("(a) English bpb by year, OCR regressed out", loc="left")
a.grid(color=GRID, lw=0.6)

res = json.loads((REPO / "reports" / "rq1" / "rq1.json").read_text(encoding="utf-8"))["models"]
names = {"main_s335m": "Transformer", "gru_50m": "GRU", "lstm_50m": "LSTM", "rnn_50m": "RNN", "ngram_kn5": "KN 5-gram"}
w = 0.8 / len(RUNS)
for j, (run, label, color) in enumerate(RUNS):
    cl = res[names[run]]["classes"]
    x = np.arange(len(CLASSES)) - 0.4 + w * (j + 0.5)
    y = np.array([cl[c]["delta"] for c in CLASSES])
    lo = y - np.array([cl[c]["ci"][0] for c in CLASSES])
    hi = np.array([cl[c]["ci"][1] for c in CLASSES]) - y
    b.errorbar(x, y, yerr=[lo, hi], fmt="o", ms=3, color=color, capsize=1.5, lw=0.9)
b.axhline(0, color=INK, lw=0.6)
b.set_xticks(range(len(CLASSES)), [CNAME[c] for c in CLASSES])
b.set_ylabel("term minus control (bits)")
b.set_title("(b) RQ1 gap by class", loc="left")
b.grid(axis="y", color=GRID, lw=0.6)

handles, labels = a.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, fontsize=8, handlelength=1.5,
           columnspacing=1.0, bbox_to_anchor=(0.52, 1.0))
fig.subplots_adjust(left=0.085, right=0.995, bottom=0.25, top=0.775)

# The proposal's figure lost marks for labels running into each other: fail if any two tick labels of panel (b)
# overlap (with 4 pt to spare) or any text leaves the figure.
fig.canvas.draw()
r = fig.canvas.get_renderer()
boxes = [t.get_window_extent(r) for t in b.get_xticklabels()]
gaps = [boxes[i + 1].x0 - boxes[i].x1 for i in range(len(boxes) - 1)]
pad = 4 / 72 * fig.dpi
problems = [f"tick labels {i + 1}/{i + 2} gap {g * 72 / fig.dpi:.1f} pt" for i, g in enumerate(gaps) if g < pad]
leg = fig.legends[0].get_window_extent(r)
for ax in (a, b):
    g = (leg.y0 - ax.title.get_window_extent(r).y1) * 72 / fig.dpi
    if g < 3:
        problems.append(f"legend {g:.1f} pt above the title {ax.get_title()!r}")
W, H = fig.get_size_inches() * fig.dpi
hidden = set()
for ax in (a, b):                                    # tick labels outside the axis limits are never drawn
    for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        for tick in axis.get_major_ticks():
            if not min(lim) <= tick.get_loc() <= max(lim):
                hidden.update({id(tick.label1), id(tick.label2)})
for t in fig.findobj(matplotlib.text.Text):
    if t.get_text() and t.get_visible() and id(t) not in hidden:
        e = t.get_window_extent(r)
        if e.x0 < 0 or e.y0 < 0 or e.x1 > W or e.y1 > H:
            problems.append(f"text outside the figure: {t.get_text()!r}")
assert not problems, "; ".join(problems)
print("tick-label gaps (pt):", [round(g * 72 / fig.dpi, 1) for g in gaps])
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"results.{ext}", dpi=220)
print("wrote", OUT / "results.pdf")
