"""Plot measured cumulative decisions on the frozen R2454 roster."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import StrMethodFormatter


def read(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    series = np.asarray([[float(r[k]) for k in ("cpu_s", "positives", "exclusions")]
                         for r in rows])
    if np.any(np.diff(series, axis=0) < 0):
        raise ValueError(f"Nonmonotone progress in {path}")
    return series.T


def main(directory):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"],
                         "font.size": 11, "pdf.fonttype": 42})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.5, 3.65), layout="constrained")
    for label, file, color, marker in [
        ("MetricTM", "certified_progress.csv", "#0072B2", "o"),
        ("Reweighted Kabsch", "Kabsch-progress.csv", "#00845E", "^"),
        ("US-align", "US-align-progress.csv", "#AD4816", "s"),
    ]:
        t, pos, neg = read(directory / file)
        ax.step(t, pos, where="post", color=color, lw=1.65, label=label)
        ax.plot(t[-1], pos[-1], marker, ms=5, color=color, clip_on=False)
        if label == "MetricTM":
            first = np.flatnonzero(pos == pos[-1])[0]
            ax.annotate(f"96 pairs by {t[first]:.2f} s", (t[first], pos[first]),
                        xytext=(45,-18), textcoords="offset points", fontsize=10,
                        arrowprops={"arrowstyle": "-", "lw": .8, "color": color})
            inset = bx.inset_axes([.28, .30, .65, .46])
            with (directory / file).open() as f:
                phase = np.array([row["phase"] for row in csv.DictReader(f)])
            start = np.flatnonzero(phase == "screen")[-1]
            unresolved = int(pos[-1]+neg[-1]) - pos - neg
            inset.step(t[start:], unresolved[start:], where="post", color=color, lw=1.1)
            inset.set_yscale("symlog", linthresh=1)
            inset.set(yticks=[0, 10, 1000], yticklabels=["0", "10", "1,000"],
                      title="Pairs still open after the initial screen")
            inset.set_xlim(t[start], t[-1]+.4)
            inset.tick_params(labelsize=8, length=2)
            inset.title.set_fontsize(9)
            inset.set_xlabel("Cumulative CPU time (s)", fontsize=8, labelpad=0)
            inset.spines[["top","right"]].set_visible(False)
            bx.step(t, neg, where="post", color=color, lw=1.8)
            bx.plot(t[-1], neg[-1], marker, ms=5, color=color)
            bx.annotate(f"{int(neg[-1]):,} certified", (t[-1], neg[-1]),
                        xytext=(-3,-14), textcoords="offset points", ha="right")
        elif np.any(neg):
            raise ValueError("A score-only search cannot exclude a pair")
    bx.axhline(0, color="#666666", ls="--", lw=1)
    bx.text(.97,.075,"Score-only searches: 0 exclusions", transform=bx.transAxes,
            ha="right", fontsize=10)
    ax.set(title="A   Pairs recovered at TM-score ≥ 0.8", ylabel="Structure pairs")
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    bx.set(title="B   Pairs certified below 0.8", ylabel="Structure pairs")
    bx.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    for panel in (ax, bx):
        panel.set_xlabel("Cumulative CPU time (s)")
        panel.set_xlim(left=0)
        panel.spines[["top","right"]].set_visible(False)
        panel.grid(axis="y", alpha=.22)
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"progress.{extension}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
