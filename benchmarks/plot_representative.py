"""Show the member pairs certified from the 29 fits to model 0 of 3D0X."""
import csv
import gzip
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
with gzip.open(ROOT / "results/test42/pairs.csv.gz", "rt") as source:
    spokes = {
        int(row["j"]): max(float(row["common"]), float(row["refined"]))
        for row in csv.DictReader(source)
        if row["target"] == "3D0X" and row["scale"] == "rna" and row["i"] == "0"
    }

models = sorted(spokes)
assert models == list(range(1, 30))
pairs = np.full((29, 29), np.nan)
for i, j in combinations(models, 2):
    a, b = spokes[i], spokes[j]
    if min(a, b) >= .95:
        pairs[j-1, i-1] = 2
    elif np.sqrt(1-a) + np.sqrt(1-b) <= np.sqrt(.2):
        pairs[j-1, i-1] = 1
    else:
        pairs[j-1, i-1] = 0

plt.rcParams.update({"pdf.fonttype": 42, "font.family": "STIXGeneral",
                     "mathtext.fontset": "stix", "font.size": 9})
colors = ["#e2e2e2", "#c67334", "#276482"]
fig, ax = plt.subplots(figsize=(3.35, 2.85), layout="constrained")
ax.imshow(pairs, extent=(.5, 29.5, 29.5, .5), cmap=ListedColormap(colors),
          interpolation="nearest", vmin=0, vmax=2)
ticks = [1, 4, 10, 15, 19, 25, 29]
ax.set(xticks=ticks, yticks=ticks, xlabel="Model number, 3D0X",
       ylabel="Model number, 3D0X")
ax.set_xticks(np.arange(.5, 30), minor=True)
ax.set_yticks(np.arange(.5, 30), minor=True)
ax.tick_params(which="minor", length=0)
ax.grid(which="minor", color="white", linewidth=.25)
ax.spines[["top", "right"]].set_visible(False)
ax.add_patch(Rectangle((3.5, 18.5), 1, 1, fill=False, edgecolor="black", lw=1.3))
assert pairs[18, 3] == 1
ax.annotate("Models 4 and 19", xy=(4.5, 19), xytext=(15, 13),
            arrowprops={"arrowstyle": "-", "color": "black"}, fontsize=9)
labels = ["Undecided", "Extra by triangle bound",
          "Both scores ≥ 0.95"]
handles = [Patch(facecolor=colors[k], label=f"{labels[k]} ({int((pairs == k).sum())})")
           for k in [2, 1, 0]]
ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.06, 1.02), fontsize=8,
          frameon=False, handlelength=1.1, labelspacing=.35)
fig.savefig(ROOT / "paper/archive/representative-en.pdf")
