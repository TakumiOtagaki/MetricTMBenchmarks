"""Join the fast screen's original unknown pairs to the final long-RNA labels."""
import argparse
import csv
import gzip
from fractions import Fraction
from pathlib import Path

import numpy as np

from benchmarks.kabsch_framework_ablation import digest
from benchmarks.threshold_kabsch import compile_exclusion, timed_run


def main(cache, out):
    previous = out.parent / "long-rna-pools"
    with (previous/"framework-kabsch-ablation.csv").open() as f:
        original = [r for r in csv.DictReader(f) if r["arm"]=="combined" and r["tau"]=="4/5"]
    with (out/"pairs.csv").open() as f:
        residual = {(r["target"],int(r["i"]),int(r["j"])) for r in csv.DictReader(f)
                    if r["final_verdict"]=="reject"}
    with gzip.open(previous/"certificates.csv.gz","rt") as f:
        positives = {(r["target"],int(r["i"]),int(r["j"])) for r in csv.DictReader(f)
                     if r["kind"]=="lower"}
    exclude = compile_exclusion()
    with (out/"open-overlap.csv").open("w") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["target","fast_open","assignment_open","both_open","fast_open_final_negative"])
        for r in original:
            t = r["target"]
            with np.load(cache / f"{t}.npz") as src:
                coords, grid = src["xyz"], src["grid"]
            hit, neg, *_ = timed_run(coords,grid,Fraction(4,5),True,exclude)
            if (digest(hit),digest(neg)) != (r["accepted_sha256"],r["excluded_sha256"]):
                raise ArithmeticError("fast-screen pair IDs differ from the original run")
            ii,jj = np.triu_indices(len(coords),1)
            def keys(mask):
                return set(zip([t]*np.count_nonzero(mask),ii[mask],jj[mask]))
            if keys(hit)!={k for k in positives if k[0]==t}:
                raise ArithmeticError("positive sets differ")
            pending = keys(~(hit|neg))
            assignment = {k for k in residual if k[0]==t}
            writer.writerow([t,len(pending),len(assignment),len(pending&assignment),len(pending-positives)])


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("cache",type=Path)
    args.add_argument("out",type=Path)
    paths = args.parse_args()
    main(paths.cache,paths.out)
