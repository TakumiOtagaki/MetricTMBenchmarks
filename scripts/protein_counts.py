"""Recount Table 3 from archived fixed-position decisions at TM-score 0.8."""
import csv
import sys
import gzip
from collections import Counter
from itertools import combinations
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent / "results/extended_study/protein_replication"


def read_pairs(prefix, suffix, field):
    pairs = {}
    with gzip.open(f"{prefix}.{suffix}.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            pair = int(row["i"]), int(row["j"])
            assert pair not in pairs
            pairs[pair] = row[field]
    return pairs


def count(roster, pdb, pool):
    rows = [r for r in roster if (r["target"], r["pool"]) == (pdb, pool)]
    classes = {int(r["local_index"]): r["geometry_class"] for r in rows}
    prefix = ROOT / f"{pdb}_{pool}"
    states = read_pairs(prefix, "states", "states_70_75_80_85_90_95")
    decisions = {ij: value[2] for ij, value in states.items()}
    if pool == "predictions":
        graph = read_pairs(prefix, "graph80", "state")
        assert all(decisions[ij] == val for ij, val in graph.items())
    else:
        graph = decisions
    ids = sorted({i for pair in graph for i in pair})
    assert len(ids) == len(set(classes.values())) == len({classes[i] for i in ids})
    assert set(graph) == set(combinations(ids, 2))
    counts = Counter(graph.values())
    assert set(counts) <= {"A", "R"}
    sites, = {int(r["sites"]) for r in rows}
    return sites, len(ids), len(graph), counts["A"], counts["R"]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ROOT = Path(sys.argv[1])
    with (ROOT / "roster.csv").open() as stream:
        roster = list(csv.DictReader(stream))
    for pdb in ("1AUD", "1EKZ", "1RGO", "2L5D"):
        length, n, *pred = count(roster, pdb, "predictions")
        sites, *nmr = count(roster, pdb, "nmr")
        assert length == sites and n == 152
        fields = [length, *pred, *nmr]
        print(pdb, *fields)
