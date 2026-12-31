"""Count rejections without superposition, from threshold_kabsch.prepare caches."""
import csv
from pathlib import Path
import sys

import numpy as np

from benchmarks.certificate_audit import scale_interval
from benchmarks.fractional_quantized import UNIT
from benchmarks.test_split import SEED
from benchmarks.threshold_kabsch import block_features, compile_exclusion


def main(cache):
    exclude = compile_exclusion()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["target", "pairs", "tau_percent", "excluded"])
    for target in ("7PTK", "7PTL", "7PTQ", "7PTS", "7QDU"):
        with np.load(cache / f"{target}.npz") as data:
            grid = data["grid"]
        n, length, _ = grid.shape
        i, j = np.triu_indices(n, 1)
        features = block_features(grid, np.random.default_rng(SEED).permutation(length))
        with open(f"results/long-rna-trees/{target}-cuts.csv") as stream:
            known = {int(r["tau_percent"]): int(r["excluded"]) for r in csv.DictReader(stream)}
        previous = np.zeros(len(i), dtype=bool)
        for pct in range(60, 81, 5):
            mask = exclude(features, i, j, scale_interval(length)[1], UNIT * length * (100-pct)//100)
            assert not np.any(previous & ~mask)
            if pct in known:
                assert mask.sum() == known[pct]
            out.writerow([target, len(i), pct, mask.sum()])
            previous = mask


if __name__ == "__main__":
    main(Path(sys.argv[1]))
