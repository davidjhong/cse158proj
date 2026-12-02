"""Make the slide images for the deck from saved results (no refitting).

    python make_slide_figures.py

writes slide_figures/*.png. Numbers come from the same files and the same bootstrap
seeds the notebook uses, so slides and notebook match.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import assignment2 as experiment
from genre_eda import GENRES, LABELS

RESULTS, POOL, OUT = Path("results"), Path("data"), Path("slide_figures")
OUT.mkdir(exist_ok=True)
COLORS = dict(zip(GENRES, ["#257de0", "#f47230", "#00b894", "#f2a600",
                           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]))
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.size": 12, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False, "lines.linewidth": 2,
})
metrics = json.loads((RESULTS / "metrics.json").read_text())
cfg = metrics["config"]


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# slide 15a: validation search (same numbers as the notebook's validation search table)
search = pd.read_csv(RESULTS / "validation_search.csv")
fig, ax = plt.subplots(figsize=(6.2, 4.6))
for context, label, color in [("recent", "BPR + recent history", "#257de0"),
                              ("full", "BPR + full history", "#f47230")]:
    d = search[search.context == context].sort_values("alpha")
    x = np.arange(len(d))
    ax.plot(x, 100 * d.validation_accuracy, color=color, marker="o", markersize=7, label=label)
    ax.annotate(label, (x[-1], 100 * d.validation_accuracy.iloc[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=11, color=INK)
best = search[search.context == "recent"].sort_values("alpha").reset_index(drop=True)
i = int(best.validation_accuracy.idxmax())
ax.annotate(f"chosen: alpha = {best.alpha[i]:g} ({100 * best.validation_accuracy[i]:.2f}%)",
            (i, 100 * best.validation_accuracy[i]), xytext=(40, -48), textcoords="offset points",
            ha="center", fontsize=11, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
ax.set_xticks(range(len(best)), [f"{a:g}" for a in best.alpha])
ax.set_xlabel("alpha (weight on the similarity term)")
ax.set_ylabel("Validation accuracy (%)")
ax.set_title("Validation search: recency helps, full history doesn't")
ax.set_xlim(-0.3, len(best) - 1 + 1.9)
save(fig, "slide15a_validation_search.png")

# slide 17: gain by genre + staying vs switching (same seeds as the notebook, so same intervals)
pred = pd.read_csv(RESULTS / "test_predictions.csv")
books = pd.read_csv(POOL / "pooled_books.csv", usecols=["item", "author"] + GENRES).set_index("item")
bits = pd.Series(sum(books[g].to_numpy().astype(np.int64) << i for i, g in enumerate(GENRES)), index=books.index)
target_bits = bits.reindex(pred.target).fillna(0).astype(np.int64).to_numpy()
rows = []
for i, g in enumerate(GENRES):
    part = pred[((target_bits >> i) & 1) == 1]
    ci = experiment.paired_bootstrap(part.hybrid_correct - part.bpr_correct, cfg["bootstrap"], cfg["seed"] + 70)
    rows.append({"genre": g, "gain": ci["delta_pp"], "lo": ci["ci95_low_pp"], "hi": ci["ci95_high_pp"]})
gains = pd.DataFrame(rows).sort_values("gain")
fig, ax = plt.subplots(figsize=(6.2, 4.6))
y = np.arange(len(gains))
ax.hlines(y, gains.lo, gains.hi, color=[COLORS[g] for g in gains.genre], linewidth=3)
ax.scatter(gains.gain, y, color=[COLORS[g] for g in gains.genre], s=60, zorder=3)
for yy, (g, v) in enumerate(zip(gains.genre, gains.gain)):
    ax.text(gains.hi.iloc[yy] + 0.06, yy, f"+{v:.2f}", va="center", fontsize=10, color=INK)
ax.axvline(0, color=MUTED, linewidth=1)
ax.set_yticks(y, [LABELS[g] for g in gains.genre])
ax.set_xlim(0, gains.hi.max() + 0.6)
ax.set_xlabel("Hybrid minus BPR, test (pp, 95% interval)")
ax.set_title("Recency helps in every genre")
ax.grid(axis="y", visible=False)
save(fig, "slide17_gain_by_genre.png")

split = pd.read_csv(RESULTS / "split_assignments.csv").sort_values(["user", "_order", "_row"], kind="stable")
previous = split[split.split.isin(["train", "validation"])].groupby("user", sort=False).tail(1).set_index("user").item
prev = previous.reindex(pred.user).to_numpy()
same_genre = (target_bits & bits.reindex(prev).fillna(0).astype(np.int64).to_numpy()) != 0
same_author = books.author.reindex(pred.target).to_numpy() == books.author.reindex(prev).to_numpy()
rows = []
for label, mask in [("Same author\nas previous book", same_author),
                    ("Same genre,\nnew author", same_genre & ~same_author),
                    ("Switches\ngenre", ~same_genre)]:
    part = pred[mask]
    ci = experiment.paired_bootstrap(part.hybrid_correct - part.bpr_correct, cfg["bootstrap"], cfg["seed"] + 80)
    rows.append({"label": label, "share": len(part) / len(pred), **ci})
ss = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(6.2, 4.2))
x = np.arange(len(ss))
ax.bar(x, ss.delta_pp, width=0.55, color="#257de0")
ax.errorbar(x, ss.delta_pp, yerr=[ss.delta_pp - ss.ci95_low_pp, ss.ci95_high_pp - ss.delta_pp],
            fmt="none", ecolor=INK, capsize=6, linewidth=1.5)
for xx, (v, share) in enumerate(zip(ss.delta_pp, ss.share)):
    ax.text(xx, ss.ci95_high_pp[xx] + 0.12, f"+{v:.2f} pp", ha="center", fontsize=12, color=INK, fontweight="bold")
    ax.text(xx, 0.12, f"{share:.0%} of users", ha="center", fontsize=10, color="white")
ax.set_xticks(x, ss.label)
ax.set_ylabel("Hybrid minus BPR, test (pp)")
ax.set_ylim(0, ss.ci95_high_pp.max() + 0.7)
ax.set_title("Recency helps most when the reader keeps going")
ax.grid(axis="x", visible=False)
save(fig, "slide17_stay_vs_switch.png")
