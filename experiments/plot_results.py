"""Draw assets/benchmark.png from results/benchmark.csv."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rows = list(csv.DictReader(open("results/benchmark.csv")))
datasets = list(dict.fromkeys(r["dataset"] for r in rows))
methods = list(dict.fromkeys(r["method"] for r in rows))
fig, axes = plt.subplots(1, len(datasets), figsize=(12, 3.8), sharey=True)
colors = ["#2a6fbb" if m.startswith("NA-") else "#b8bec6" for m in methods]
for ax, dataset in zip(axes, datasets):
    sub = [r for r in rows if r["dataset"] == dataset]
    pos = np.arange(len(sub))
    mean = [float(r["acc_mean"]) for r in sub]
    ax.barh(pos, mean, xerr=[float(r["acc_std"]) for r in sub], color=colors)
    for p, value in zip(pos, mean):
        ax.text(80.5, p, f"{value:.1f}", va="center", fontsize=8)
    ax.set_title(dataset)
    ax.set_xlim(80, 100)
    ax.set_xlabel("Accuracy on unlabeled samples (%)")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_yticks(np.arange(len(methods)), methods)
axes[0].invert_yaxis()
fig.suptitle("20% labeled, fixed parameters, 30 seeds (axis starts at 80%)")
fig.tight_layout()
fig.savefig("assets/benchmark.png", dpi=160)
