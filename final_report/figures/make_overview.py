"""Draw final_report/figures/overview.{pdf,png}: input -> model -> output with a real prediction, and the date split.

The progress report lost 0.5 because Figure 1 described input and output only in words (TA, 2026-11-30): this version
shows a held-out sentence and the model's actual next-token guesses (numbers from reports/examples/report_examples.md,
main_s335m step 45,776). Drawn at the printed size (5.5 in), so every font size is the size on the page (>= 7.5 pt).

    python final_report/figures/make_overview.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent
RED, GREEN, BLUE, INK, GREY = "#c0504d", "#4f8a5b", "#3f5f9a", "#222222", "#6b6b6b"
FILL = {"in": "#eef3ea", "tok": "#f1f1f1", "model": "#f3ede3", "out": "#e9eef6", "ex": "#fbfaf6"}
W, H = 5.5, 2.48
TITLE, BODY, SMALL = 8.5, 8.0, 7.5
# held-out American Stories sentence, 1944-01-26 (never seen in training): "... to make possible a Pearl Harbor in
# reverse." For three tokens: bits under the model, and its top guesses with probabilities.
EXAMPLE = [(" Pearl", 17.3, ["successful .06", "new .04", "great .03"]),
           (" Harbor", 0.1, ["Harbor .95", "Har .02", "harbor .01"]),
           (" reverse", 20.9, ["the .41", "Hawaii .11", "Alaska .09"])]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "pdf.fonttype": 42})
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
texts = []                                          # (text, (x, w)) checked for overflow below
TOP, TH = 1.50, 0.92                                # pipeline row


def box(x, w, title, lines, fill, y=TOP, h=TH):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fill, ec=INK, lw=0.8))
    texts.append((ax.text(x + w / 2, y + h - 0.07, title, ha="center", va="top", fontsize=TITLE,
                          fontweight="bold"), (x, w)))
    if lines:
        texts.append((ax.text(x + w / 2, y + h - 0.26, "\n".join(lines), ha="center", va="top", fontsize=BODY,
                              linespacing=1.12), (x, w)))


def arrow(x0, x1, y=TOP + TH / 2):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=8, lw=0.8, color=INK,
                                 shrinkA=0, shrinkB=0))


box(0.02, 1.46, "Input", ["text up to 30 June 1939:", "US newspapers, German", "newspapers in the original,",
                          "books, law, science"], FILL["in"])
box(1.60, 0.84, "Tokenizer", ["byte-level BPE,", "49,152 tokens,", "trained on the", "same text"], FILL["tok"])
box(2.56, 0.98, "Transformer", ["decoder-only,", "349M parameters,", "random init.,", "12.0B tokens seen"],
    FILL["model"])
box(3.66, 1.82, "Output: p(next token)", ["bits per byte by year:", "where knowledge ends;",
                                           "surprisal and forced", "choice: RQ1, RQ3"], FILL["out"])
arrow(1.48, 1.60)
arrow(2.44, 2.56)
arrow(3.54, 3.66)

# example row
EY, EH = 0.50, 0.90
ax.add_patch(FancyBboxPatch((0.02, EY), W - 0.04, EH, boxstyle="round,pad=0,rounding_size=0.06", fc=FILL["ex"],
                            ec=GREY, lw=0.7))
LW = 1.50                                           # left column: source, quote, reading
lead = ax.text(0.10, EY + EH - 0.07, "Held-out article,\n26 Jan 1944:", ha="left", va="top", fontsize=BODY,
               fontweight="bold", linespacing=1.1)
quote = ax.text(0.10, EY + EH - 0.34, "“… to make possible a\nPearl Harbor in reverse.”", ha="left",
                va="top", fontsize=BODY, style="italic", linespacing=1.1)
note = ax.text(0.10, EY + 0.06, "knows the place,\nnot the attack", ha="left", va="bottom", fontsize=BODY,
               color=BLUE, style="italic", linespacing=1.1)
texts += [(lead, (0.02, LW)), (quote, (0.02, LW)), (note, (0.02, LW))]
x0, cw = 0.02 + LW + 0.05, (W - 0.04 - LW - 0.10) / 3
for i, (tok, bits, guesses) in enumerate(EXAMPLE):
    x = x0 + i * cw
    head = ax.text(x + cw / 2, EY + EH - 0.07, f"next word “{tok.strip()}”\n{bits:.1f} bits",
                   ha="center", va="top", fontsize=BODY, fontweight="bold", color=RED if bits > 5 else GREEN,
                   linespacing=1.1)
    g = ax.text(x + cw / 2, EY + EH - 0.42, "model's top guesses:\n" + "\n".join(guesses), ha="center", va="top",
                fontsize=SMALL, linespacing=1.08)
    texts += [(head, (x, cw)), (g, (x, cw))]
    if i:
        ax.plot([x, x], [EY + 0.08, EY + EH - 0.08], color=GREY, lw=0.4)

# date split: 1900 ... 1955 over [0.15, 5.35]
X = lambda yr: 0.15 + (yr - 1900) / 55 * 5.2      # noqa: E731
y0, hh = 0.13, 0.21
ax.add_patch(Rectangle((X(1900), y0), X(1939.5) - X(1900), hh, fc=GREEN, ec="none"))
ax.add_patch(Rectangle((X(1939.5), y0), X(1939.67) - X(1939.5), hh, fc=GREY, ec="none"))
ax.add_patch(Rectangle((X(1939.67), y0), X(1955) - X(1939.67), hh, fc=RED, ec="none"))
ax.text(X(1919.75), y0 + hh / 2, "TRAIN  1900 – 1939-06-30  (2 % of every year held out)", ha="center",
        va="center", color="white", fontsize=BODY, fontweight="bold")
ax.text(X(1947.3), y0 + hh / 2, "TEST only  1939-09 – 1955", ha="center", va="center", color="white",
        fontsize=BODY, fontweight="bold")
ax.text(X(1939.58), 0.02, "Jul–Aug 1939: never trained on or scored", ha="center", va="bottom",
        fontsize=SMALL, color=GREY)

fig.canvas.draw()
r = fig.canvas.get_renderer()
inch = fig.dpi
bad = []
for t, (x, w) in texts:                            # every label must sit inside its box with a margin
    bb = t.get_window_extent(r)
    if not (bb.x0 / inch >= x + 0.03 and bb.x1 / inch <= x + w - 0.03):
        bad.append(f"{t.get_text()[:30]!r}: text {bb.x0 / inch:.3f}..{bb.x1 / inch:.3f} "
                   f"(width {bb.width / inch:.3f}), box {x:.3f}..{x + w:.3f}")
assert not bad, "\n".join(bad)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"overview.{ext}", dpi=220)
print("wrote", OUT / "overview.pdf")
