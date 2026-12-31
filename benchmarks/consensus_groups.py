"""Partition each test42 target into cliques of direct and center-supported edges."""
import csv
import gzip
from collections import defaultdict
from fractions import Fraction
from math import nextafter, sqrt
from itertools import combinations
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "results" / "test42"


def reaches_cutoff(x, y, cutoff):
    """x,y are exact rational spoke losses. Test sqrt(x)+sqrt(y) <= sqrt(1-cutoff)."""
    slack = 1-cutoff-x-y
    return slack >= 0 and slack**2 >= 4*x*y


def center_pair_bounds(scores, tau):
    """Map unordered member pairs to (lower bound, center) via two close spokes.

    scores maps sorted, distinct model indices to feasible score lower bounds
    within one fixed-correspondence, common-scale ensemble. Only original
    spokes are used. A pair may be inferred even if absent from scores.
    """

    if not 0 <= tau <= 1:
        raise ValueError("expected a score cutoff in [0, 1]")
    cutoff = Fraction(str(tau))
    neighbors = defaultdict(list)
    for (i, j), score in scores.items():
        if not i < j or not 0 <= score <= 1:
            raise ValueError("expected ordered indices and a feasible score in [0, 1]")
        spoke = Fraction(str(score))
        if spoke >= cutoff:
            neighbors[i].append((j, 1-spoke))
            neighbors[j].append((i, 1-spoke))
    inferred = {}
    for center in sorted(neighbors):
        for (i, x), (j, y) in combinations(sorted(neighbors[center]), 2):
            if not reaches_cutoff(x, y, cutoff):
                continue
            # Evaluate 1-x-y exactly before the single radical; guard rounding
            # against the same decimal-score convention used for input.
            lower = max(tau, float(1-x-y) - 2*sqrt(float(x*y)))
            if not reaches_cutoff(x, y, Fraction(str(lower))):
                lower = max(tau, nextafter(lower, 0.0))
                if not reaches_cutoff(x, y, Fraction(str(lower))):
                    lower = tau
            if (i, j) not in inferred or lower > inferred[i, j][0]:
                inferred[i, j] = lower, center
    return inferred


def partition(neighbors):
    remaining = set(neighbors)
    while remaining:
        candidates = remaining.copy()
        group = []
        while candidates:
            chosen = max(candidates, key=lambda i: (len(neighbors[i] & candidates), -i))
            group.append(chosen)
            candidates &= neighbors[chosen]
        remaining.difference_update(group)
        yield group


def main():
    methods = defaultdict(list)
    with (DATA / "manifest.csv").open() as source:
        for row in csv.DictReader(source):
            methods[row["target"]].append(row["method"])
    pairs = defaultdict(dict)
    with gzip.open(DATA / "pairs.csv.gz", "rt") as source:
        for row in csv.DictReader(source):
            if row["scale"] == "rna":
                pair = tuple(sorted((int(row["i"]), int(row["j"]))))
                pairs[row["target"]][pair] = max(float(row["common"]), float(row["refined"]))
    with (DATA / "consensus_groups.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["target", "tau", "members", "n_methods", "min_pair_lower"])
        for target, scores in sorted(pairs.items()):
            n = len(methods[target])
            assert len(scores) == n * (n - 1) // 2
            for tau in (0.75, 0.8, 0.85):
                inferred = center_pair_bounds(scores, tau)
                lower_bounds = scores.copy()
                for pair, (lower, _) in inferred.items():
                    lower_bounds[pair] = max(lower_bounds[pair], lower)
                neighbors = {i: set() for i in range(n)}
                for (i, j), lower in lower_bounds.items():
                    if lower >= tau:
                        neighbors[i].add(j)
                        neighbors[j].add(i)
                groups = list(partition(neighbors))
                assert sorted(i for group in groups for i in group) == list(range(n))
                for group in groups:
                    members = sorted(group)
                    lower = min((lower_bounds[pair] for pair in combinations(members, 2)), default=None)
                    assert lower is None or lower >= tau
                    writer.writerow([target, tau, " ".join(map(str, members)),
                                     len({methods[target][i] for i in members}),
                                     "" if lower is None else lower])


if __name__ == "__main__":
    main()
