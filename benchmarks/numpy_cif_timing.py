"""Time the two NumPy workflows from staged CIFs and verify every pair decision."""
import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.cif_trace import read_trace
from benchmarks.test_split import OUT, SEED, rna_scale, run


def benchmark(cache, fasta, output):
    groups = defaultdict(list)
    with (OUT / "manifest.csv").open() as manifest:
        for row in csv.DictReader(manifest):
            if row["status"] == "ok":
                groups[row["target"]].append(cache / (row["sha256"] + ".cif"))

    expected = defaultdict(dict)
    with gzip.open(OUT / "pairs.csv.gz", "rt") as pairs:
        for row in csv.DictReader(pairs):
            if row["scale"] == "rna":
                pair = int(row["i"]), int(row["j"])
                lower = max(float(row["common"]), float(row["refined"]))
                upper = float(row["match"])
                expected[row["target"]][pair] = 1 if lower >= .8 else -1 if upper < .8 else 0

    with output.open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("target,repeat,workflow,read_s,total_s,accepted,rejected,unresolved".split(","))
        for index, (target, paths) in enumerate(sorted(groups.items())):
            labels = [value for _, value in sorted(expected[target].items())]
            for repeat in range(3):
                methods = ["fit_first", "screen_first"]
                if (index + repeat) % 2:
                    methods.reverse()
                for method in methods:
                    start = perf_counter()
                    seq = "".join((fasta / (target + ".fasta")).read_text().splitlines()[1:])
                    coords = np.stack([read_trace(path.read_bytes(), seq)[2] for path in paths])
                    loaded = perf_counter()
                    decisions, _ = run(coords, rna_scale(len(seq)), .8, SEED + int(target, 36), method)
                    elapsed = perf_counter() - start
                    np.testing.assert_array_equal(decisions, labels)
                    writer.writerow([target, repeat, method, loaded - start, elapsed,
                                     *(int(np.sum(decisions == v)) for v in (1, -1, 0))])


if __name__ == "__main__":
    benchmark(*(Path(arg) for arg in sys.argv[1:]))
