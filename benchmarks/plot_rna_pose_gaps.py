"""Plot the empirical distribution of certified improvements, grouped by RNA length."""
import argparse
import csv
import gzip
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LENGTH = {"1OSU":6, "1RXA":8, "2IXZ":8, "2OJ7":8, "2OJ8":8,
          "1IDV":10, "1R4H":10, "1KAJ":32, "2NC1":67, "6WLJ":130}


def plot(folder):
    groups = defaultdict(list)
    with gzip.open(folder/"verified-all.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    seen = set()
    for row in rows:
        target = row["target"]
        key = (target, int(row["i"]), int(row["j"]))
        if key in seen:
            raise ValueError(f"Duplicate pair {key}")
        seen.add(key)
        groups[target].append(max(Fraction(0), Fraction(row["gap_floor"])))
    if set(groups) != set(LENGTH) or any(len(v)!=128 for v in groups.values()):
        raise ValueError("Incomplete sample")
    plt.rcParams.update({"font.family":"serif", "font.serif":["STIXGeneral"], "font.size":11, "pdf.fonttype":42})
    fig, axes = plt.subplots(2,3, figsize=(9.6,5.4), sharex=True, sharey=True, layout="constrained")
    with (folder/"by-length.csv").open("w") as out:
        writer = csv.writer(out,lineterminator="\n")
        writer.writerow(["residues","targets","pairs","positive_bound","at_least_0.05","at_least_0.10","at_least_0.15","max_bound"])
        for length,ax in zip(sorted(set(LENGTH.values())),axes.flat):
            targets = sorted(t for t in groups if LENGTH[t]==length)
            gains = [v for t in targets for v in groups[t]]
            counts = [sum(v>=Fraction(k,100) for v in gains) for k in [5,10,15]]
            positive = sum(v>0 for v in gains)
            writer.writerow([length," ".join(targets),len(gains),positive,*counts,str(max(gains))])
            # Strict survival function includes only proven positive gains at x = 0.
            distinct, freq = np.unique([float(v) for v in gains if v>0],return_counts=True)
            x = np.r_[0,distinct,.35]
            y = np.r_[positive,positive-np.cumsum(freq),0]*100/len(gains)
            ax.step(x,y,where="post",color="#12658A",lw=1.8)
            ax.set_title(f"{length} residues", loc="left", fontweight="bold")
            ax.text(.98,.95,f"{len(targets)} target{'s' if len(targets)>1 else ''} · {len(gains)} pairs",
                    ha="right",va="top",transform=ax.transAxes,fontsize=10)
            ax.axvline(.1,ls=":",lw=.9,color=".48")
            ax.axvline(.15,ls=":",lw=.9,color=".48")
            ax.grid(axis="y",alpha=.18)
            ax.spines[["right","top"]].set_visible(False)
            ax.set(xlim=(0,.35),ylim=(-2,101),xticks=[0,.10,.15,.25,.35],yticks=[0,25,50,75,100])
    fig.supxlabel("Certified TM-score gain above the full-chain start")
    fig.supylabel("Pairs with a larger certified gain (%)")
    for ext in ("png","pdf"):
        fig.savefig(folder/f"gain-by-length.{ext}",dpi=200)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    plot(p.parse_args().folder)
