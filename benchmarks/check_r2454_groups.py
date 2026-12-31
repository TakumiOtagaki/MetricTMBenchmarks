"""Recheck exercise 14 from the archived threshold graph, without rescoring poses."""
import csv
import gzip
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "reports/followup/md/R2454/full_graph"


def large_cliques(graph, chosen, candidates, minimum):
    """Visit every clique above or at the minimum once, including nonmaximal ones."""
    if len(chosen) >= minimum:
        yield tuple(sorted(chosen))
    while candidates and len(chosen) + len(candidates) >= minimum:
        v = candidates.pop()
        # Include v now. Subsequent iterations exclude it.
        yield from large_cliques(graph, chosen + (v,), candidates & graph[v], minimum)


def components(graph):
    # Isolated models omitted by the edge list cannot affect the largest component.
    unseen = set(graph)
    while unseen:
        queue = [unseen.pop()]
        for v in queue:
            new = graph[v] & unseen
            unseen -= new
            queue.extend(new)
        yield len(queue), sum(len(graph[v]) for v in queue) // 2


def check_early_bound(graph):
    """Reconstruct the permissive graph from the snapshot and check the 65 cuts."""
    candidates = {v: set(edges) for v, edges in graph.items()}
    cuts = set()
    count = 0
    with gzip.open(DATA / "open_k8.csv.gz", "rt") as stream:
        for count, row in enumerate(csv.DictReader(stream), 1):
            i, j = int(row["archive_i"]), int(row["archive_j"])
            if i >= j or j in candidates.setdefault(i, set()):
                raise ValueError(f"Invalid open edge {i}, {j}")
            candidates[i].add(j)
            candidates.setdefault(j, set()).add(i)
            if int(row["used_for_exclusion"]):
                cuts.add((i, j))
    if count != 42961 or len(cuts) != 65:
        raise ValueError("Unexpected snapshot size")
    groups = [c for c in large_cliques(candidates, (), set(candidates), 8) if len(c) == 8]
    if len(groups) != 609 or any(not any(i in c and j in c for i, j in cuts) for c in groups):
        raise ValueError("Expected 609 groups of eight, each hit by a cut")
    print(f"{len(cuts)} exclusions cover all {len(groups)} possible groups of eight")


def main():
    graph = defaultdict(set)
    with gzip.open(DATA / "archive_positive_pairs.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            x, y = int(row["archive_i"]), int(row["archive_j"])
            if x == y or y in graph[x]:
                raise ValueError(f"Invalid edge {x}, {y}")
            graph[x].add(y)
            graph[y].add(x)
    with (DATA / "maximum_confirmed_groups.csv").open() as stream:
        expected = sorted(tuple(sorted(map(int, row["members"].split())))
                          for row in csv.DictReader(stream))
    sizes = list(components(graph))
    found = sorted(large_cliques(graph, (), set(graph), 7))
    if sum(edges for _, edges in sizes) != 7067 or max(sizes) != (2921, 6737):
        raise ValueError("Unexpected edge count or largest component")
    if found != expected or [len(group) for group in found] != [7, 7, 7]:
        raise ValueError(f"Unexpected cliques of size >= 7: {found}")
    if 7464 in graph[4724]:
        raise ValueError("The two alternative members are adjacent")
    check_early_bound(graph)
    print("Largest component (vertices, edges):", max(sizes))
    print("All cliques of size >= 7:", *found, sep="\n")


if __name__ == "__main__":
    main()
