"""Step 4: draw the three figures used in the README and report."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ecgaf import CLASSES, FS
from ecgaf.data import load_record
from ecgaf.preprocess import bandpass
from ecgaf.rpeaks import detect_rpeaks

OUT = Path(__file__).resolve().parents[1] / "results"
results = json.loads((OUT / "experiments.json").read_text())

# Figure 1: a normal and an AF recording, filtered, with detected beats.
fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
for ax, (name, title) in zip(axes, [("A00001", "Normal rhythm: evenly spaced beats (dots = detected R-peaks)"),
                                    ("A00004", "Atrial fibrillation: irregular spacing")]):
    x = bandpass(load_record(name))[: 10 * FS]
    peaks = detect_rpeaks(x)
    ax.plot(np.arange(len(x)) / FS, x, lw=0.8, color="0.2")
    ax.plot(peaks / FS, x[peaks], "o", ms=5, color="tab:red")
    ax.set_title(f"{title} (record {name})", loc="left", fontsize=10)
    ax.set_ylabel("mV")
axes[1].set_xlabel("time (s)")
fig.tight_layout()
fig.savefig(OUT / "example_recordings.png", dpi=150)

# Figure 2: confusion matrix of the full model, as a share of each true class.
cm = np.array(results["full model"]["confusion_matrix"])
share = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{share[i, j]:.0%}\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                color="white" if share[i, j] > 0.5 else "black")
labels = ["Normal", "AF", "Other", "Noisy"]
ax.set_xticks(range(4), labels)
ax.set_yticks(range(4), labels)
ax.set_xlabel("predicted")
ax.set_ylabel("true")
ax.set_title("Full model, 5-fold cross-validation", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "confusion_matrix.png", dpi=150)

# Figure 3: challenge score of every experiment, with fold-to-fold spread.
names = sorted(results, key=lambda n: results[n]["score"])
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.barh(names, [results[n]["score"] for n in names],
        xerr=[results[n]["fold_std"] for n in names], color="tab:blue", ecolor="0.3")
for i, n in enumerate(names):
    ax.text(results[n]["score"] + 0.02, i, f"{results[n]['score']:.3f}", va="center", fontsize=8)
ax.set_xlim(0, 1)
ax.set_xlabel("challenge score (mean F1 of Normal, AF, Other)")
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "ablation.png", dpi=150)
print("figures saved to results/")
