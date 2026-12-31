"""Multiresidue loss bounds via threshold layers of residue-spacing conflicts.

The public functions consume a matrix of dimensionless pair discrepancies. The
main kernels use finite double precision and assume fixed residue correspondence.
"""
import argparse
import csv
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from scipy.spatial.distance import pdist

from benchmarks.test_split import SEED, fit, refinement, rna_scale, sites
from metrictm import matching_features, two_point_penalty


# Dimensionless residual radii; fixed before running the benchmark.
GRID = np.array([.25, .5, .75, 1., 1.25, 1.5, 2., 2.5, 3., 4., 6., 8.])


@njit(cache=True)
def _loss(x):
    # Stable when x is so large that x*x would overflow.
    if x > 1:
        return 1 / (1 + (1/x)**2)
    return x*x / (1 + x*x)


@njit(cache=True)
def _partition_bad(gaps, cutoff, colors, forbidden):
    forbidden[:] = -1
    ncliques = 0
    for i in range(len(gaps)):
        for j in range(i):
            if gaps[i, j] <= cutoff:
                forbidden[colors[j]] = i
        color = 0
        while color < ncliques and forbidden[color] == i:
            color += 1
        colors[i] = color
        ncliques = max(ncliques, color + 1)
    return len(gaps) - ncliques


@njit(cache=True)
def _greedy_layer_loss(gaps, grid):
    """Integrate certified counts from independent greedy clique partitions."""
    colors = np.empty(len(gaps), dtype=np.intp)
    forbidden = np.empty_like(colors)
    bad_at_least = 0
    total = 0.
    # A lower bound on the number of bad sites at a larger radius is valid
    # at every smaller radius as well, even if greedy coloring gets worse.
    for k in range(len(grid)-1, -1, -1):
        bad_at_least = max(bad_at_least, _partition_bad(gaps, 2*grid[k], colors, forbidden))
        last = 0. if k == 0 else _loss(grid[k-1])
        total += (_loss(grid[k])-last)*bad_at_least
    return total


@njit(cache=True)
def _complete_layer_levels(gaps):
    """Reciprocal-nearest-neighbor complete linkage using minimum similarities.

    Merge heights are the minimum inter-child discrepancy. Nonadjacent joins
    may be produced out of order. The cut below any node's merge height still
    comprises conflict cliques. Storing gap values directly avoids cancellation
    in a conversion to dissimilarities of the form max_gap - gap.
    """
    sim = gaps.copy()
    length = len(sim)
    active = np.ones(length, dtype=np.uint8)
    chain = np.empty(length, dtype=np.intp)
    levels = np.empty(length-1)
    count = 0
    nch = 0
    while count < length-1:
        if nch == 0:
            for j in range(length):
                if active[j]:
                    chain[0] = j
                    break
            nch = 1
        i = chain[nch-1]
        best = -1
        if nch >= 2:
            # Prefer the chain predecessor in ties, so equal features terminate.
            best = chain[nch-2]
        value = -1. if best < 0 else sim[i, best]
        for j in range(length):
            if active[j] and i != j and sim[i, j] > value:
                best, value = j, sim[i, j]
        if nch < 2 or best != chain[nch-2]:
            chain[nch] = best
            nch += 1
            continue
        levels[count] = value
        count += 1
        for j in range(length):
            if active[j] and j != i and j != best:
                sim[best, j] = sim[j, best] = min(sim[i, j], sim[best, j])
        active[i] = 0
        nch -= 2
    return levels


@njit(cache=True)
def _anchor_loss(gaps, grid):
    """Condition on the site with the smallest residual and its residual bin."""
    length = len(gaps)
    # If every residual exceeds the final radius, all sites lose Q(radius).
    best = length * _loss(grid[-1])
    a = 0.
    for b in grid:
        qa = _loss(a)
        common = length * qa
        if common >= best:
            break
        for i in range(length):
            # If i has the smallest residual in [a,b], each j has residual
            # at least max(a, s_ij-b). Bounds for all j add under that same pose.
            total = common
            for j in range(length):
                if gaps[i, j] > a + b:
                    total += _loss(gaps[i, j] - b) - qa
                    if total >= best:
                        break
            best = min(best, total)
        a = b
    return best


def _matrix(gaps):
    gaps = np.asarray(gaps, dtype=float)
    if (gaps.ndim != 2 or len(gaps) == 0 or gaps.shape[0] != gaps.shape[1]
            or not np.isfinite(gaps).all() or (gaps < 0).any()
            or np.any(gaps.diagonal()) or not np.array_equal(gaps, gaps.T)):
        raise ValueError("need a finite, nonnegative symmetric matrix with zero diagonal")
    return gaps


def layer_upper(gaps, method="complete", grid=GRID):
    """Score upper bound for dimensionless residue-spacing discrepancies."""
    gaps = _matrix(gaps)
    if method in ("grid", "anchor"):
        grid = np.asarray(grid, dtype=float)
        if (grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all()
                or grid[0] <= 0 or np.any(np.diff(grid) <= 0)):
            raise ValueError("grid must contain finite, increasing positive radii")
        loss = _greedy_layer_loss(gaps, grid) if method == "grid" else _anchor_loss(gaps, grid)
    elif method == "complete":
        loss = sum(_loss(s/2) for s in _complete_layer_levels(gaps))
    else:
        raise ValueError("method must be complete, grid or anchor")
    return 1 - loss / len(gaps)


@njit(cache=True)
def _evaluate_batch(lengths, left, right, length, d, method, grid):
    scores = np.empty(len(left))
    gaps = np.zeros((length, length))
    for k in range(len(left)):
        a, b = left[k], right[k]
        edge = 0
        for u in range(length):
            for v in range(u+1, length):
                gap = abs(lengths[a, edge] - lengths[b, edge])/d
                gaps[u, v] = gaps[v, u] = gap
                edge += 1
        if method == 2:
            loss = _anchor_loss(gaps, grid)
        elif method == 1:
            loss = _greedy_layer_loss(gaps, grid)
        else:
            loss = 0.
            for s in _complete_layer_levels(gaps):
                loss += _loss(s/2)
        scores[k] = 1 - loss/length
    return scores


def benchmark(coords, d, tau, mode, seed=SEED, batch=256):
    """In-memory screen then fit. Only deferred pairs incur layer-bound work."""
    start = perf_counter()
    n, length = coords.shape[:2]
    rng = np.random.default_rng(seed)
    pivot = rng.integers(n)
    ref_poses = fit(coords, coords[pivot:pivot+1], np.ones((1, length, 1)))
    edges = np.stack([rng.permutation(length)[:length//2*2].reshape(-1, 2) for _ in range(8)])
    features = np.stack([matching_features(x, edges) for x in coords])
    internal = np.stack([pdist(x) for x in coords]) if mode != "baseline" else None
    prep_s = perf_counter() - start
    layer_s = fit_s = 0.
    pairs = n*(n-1)//2
    outcomes = np.empty(pairs, dtype=np.int8)
    added = base_reject = common_hits = below_half = final_hits = fits = 0
    idx = np.arange(n)
    cursor = 0
    for i in range(n-1):
        for j0 in range(i+1, n, batch):
            js = idx[j0:j0+batch]
            states = np.zeros(len(js), dtype=np.int8)
            score = sites(ref_poses[js], ref_poses[i], d).mean(axis=1)
            states[score >= tau] = 1
            common_hits += np.sum(states == 1)
            remain = np.flatnonzero(states == 0)
            if len(remain):
                loss = two_point_penalty(abs(features[js[remain]]-features[i])/d)
                upper = 1 - loss.sum(axis=2).max(axis=1)/length
                states[remain[upper < tau]] = -1
                base_reject += np.count_nonzero(upper < tau)
            remain = np.flatnonzero(states == 0)
            if len(remain) and mode != "baseline":
                tick = perf_counter()
                bounds = _evaluate_batch(internal, np.full(len(remain), i), js[remain], length, d,
                                         {"complete": 0, "grid": 1, "anchor": 2}[mode], GRID)
                mask = bounds < tau
                below_half += np.count_nonzero(bounds < .5)
                added += np.count_nonzero(mask)
                states[remain[mask]] = -1
                remain = remain[~mask]
                layer_s += perf_counter()-tick
            if len(remain):
                tick = perf_counter()
                a = coords[js[remain]]
                b = np.broadcast_to(coords[i], a.shape)
                initial = sites(fit(a, b, np.ones((1, length, 1))), b, d)
                feasible = initial.mean(axis=1)
                redo = feasible < tau
                if np.any(redo):
                    feasible[redo] = refinement(a[redo], b[redo], d, initial[redo])
                fits += len(a)
                states[remain[feasible >= tau]] = 1
                final_hits += np.count_nonzero(feasible >= tau)
                fit_s += perf_counter()-tick
            outcomes[cursor:cursor+len(js)] = states
            cursor += len(js)
    elapsed = perf_counter()-start
    assert cursor == pairs
    return outcomes, dict(pairs=pairs, common_hits=common_hits, baseline_reject=base_reject,
                          additional_reject=added, layer_below_half=below_half, fits=fits,
                          refined_hits=final_hits, accepted=np.count_nonzero(outcomes == 1),
                          unresolved=np.count_nonzero(outcomes == 0), rejected=np.count_nonzero(outcomes < 0),
                          total_s=elapsed, prep_s=prep_s, layer_s=layer_s, fit_s=fit_s,
                          label_sha256=hashlib.sha256(outcomes.tobytes()).hexdigest())


def warmup():
    internal = np.ones((2, 6))
    for mode in (0, 1, 2):
        _evaluate_batch(internal, np.array([0]), np.array([1]), 4, 1., mode, GRID)


def load_decoys(cache):
    manifest = Path(__file__).resolve().parents[1] / "results/test42/manifest.csv"
    groups = {}
    with manifest.open() as f:
        for row in csv.DictReader(f):
            if row["status"] == "ok":
                groups.setdefault(row["target"], []).append(cache / (row["sha256"] + ".npy"))
    for t, paths in sorted(groups.items()):
        coords = np.stack([np.load(p).astype(float) for p in paths])
        yield t, coords, rna_scale(coords.shape[1]), SEED + int(t, 36)


def integer_tree_upper(x, y, scale_hi, denominator=1000000):
    """Outward score certificate on quantized coordinates; return numerator, denominator.

    Inputs are integer coordinates rounded to the nearest 1e-4 angstrom.
    scale_hi is an upper enclosure in the same units. Each merged term is
    independently rounded downward on a fixed rational loss grid.
    """
    from benchmarks.certificate_audit import int_length
    length = len(x)
    gaps = np.zeros((length, length), dtype=np.int64)
    for i in range(length):
        for j in range(i):
            dx, dy = int_length(x[i]-x[j]), int_length(y[i]-y[j])
            gaps[i, j] = gaps[j, i] = max(0, abs(dx-dy)-5)
    return _integer_tree_num(gaps, scale_hi, denominator), length*denominator


def _integer_tree_num(gaps, scale_hi, denominator):
    # All arguments to the merge comparisons are exact small integers. They
    # are returned as float64, so check their range before converting back.
    if gaps.max() >= 2**53:
        raise ValueError("integer gaps exceed exact double precision")
    lower_loss = 0
    for height in _complete_layer_levels(gaps):
        h = int(height)
        lower_loss += denominator*h*h // (h*h+4*int(scale_hi)**2)
    return len(gaps)*denominator - lower_loss


@njit(cache=True)
def _integer_grid_num(gaps, cutoffs, increments, denominator):
    colors = np.empty(len(gaps), dtype=np.intp)
    forbidden = np.empty_like(colors)
    bad = 0
    lower_loss = 0
    for k in range(len(cutoffs)-1,-1,-1):
        bad = max(bad, _partition_bad(gaps, cutoffs[k], colors, forbidden))
        lower_loss += bad*increments[k]
    return len(gaps)*denominator - lower_loss


def audit_decoy_certificates(cache, out):
    """Outward-rounded upper numerators for every pair and both clique methods."""
    import gzip
    from fractions import Fraction
    from math import lcm
    from scipy.spatial.distance import squareform
    from benchmarks.certificate_audit import int_length, scale_interval
    manifest = Path(__file__).resolve().parents[1] / "results/test42/manifest.csv"
    groups = {}
    with manifest.open() as f:
        for row in csv.DictReader(f):
            if row["status"] == "ok":
                groups.setdefault(row["target"], []).append(row["sha256"])
    grid = [Fraction(float(v)) for v in GRID]
    loss = [Fraction(0)] + [v*v/(1+v*v) for v in grid]
    grid_den = lcm(*(v.denominator for v in loss))
    increments = np.array([int((b-a)*grid_den) for a,b in zip(loss,loss[1:])],dtype=np.int64)
    with gzip.open(out, "xt", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["target","i","j","tree_numerator","tree_denominator","grid_numerator","grid_denominator"])
        for target, hashes in sorted(groups.items()):
            distances = []
            for sha in hashes:
                x = np.load(cache/(sha+".grid.npy"))
                length = len(x)
                a,b = np.triu_indices(length,1)
                distances.append(np.array([int_length(vec) for vec in x[a]-x[b]], dtype=np.int64))
            scale_hi = scale_interval(length)[1]
            # Integer gap > floor(2*t*d_hi) is equivalent to strict real >.
            cut = np.array([int(2*t*scale_hi) for t in grid],dtype=np.int64)
            if length*grid_den > np.iinfo(np.int64).max:
                raise ValueError("grid loss exceeds integer accumulator range")
            for i,j in zip(*np.triu_indices(len(hashes),1)):
                gaps = squareform(np.maximum(0,abs(distances[i]-distances[j])-5))
                n_tree = _integer_tree_num(gaps, scale_hi, 1000000)
                n_grid = _integer_grid_num(gaps,cut,increments,grid_den)
                writer.writerow([target,i,j,n_tree,length*1000000,n_grid,length*grid_den])


def compare_decoy_certificates(cache, out):
    """All-pair comparisons with an all-edge two-site control, without timing."""
    import gzip
    from benchmarks.fractional_matching import EdgeSet, full_edges, upper_bound
    prior = Path(__file__).resolve().parents[1] / "results/extended_study/fractional/bounds.csv.gz"
    with gzip.open(prior,"rt") as f:
        recorded = {(r["target"],int(r["i"]),int(r["j"])):float(r["dense_fractional"])
                    for r in csv.DictReader(f)}
    joined = 0
    with out.open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["target","length","tau","pairs","fixed8","fractional","grid","complete","anchor",
                         "any_multiresidue","multiresidue_extra_to_fixed8",
                         "multiresidue_extra_to_fractional","fractional_extra_to_multiresidue","union_all"])
        for target, coords, d, seed in load_decoys(cache):
            n,length = coords.shape[:2]
            lengths = np.stack([pdist(x) for x in coords])
            a, b = np.triu_indices(n, 1)
            r = np.random.default_rng(seed)
            r.integers(n)
            edges = np.stack([r.permutation(length)[:2*(length//2)].reshape(-1,2) for _ in range(8)])
            feat = np.stack([matching_features(x,edges) for x in coords])
            # The decoy target pools are small. Avoid an n-pair allocation of
            # matching features by evaluating this control in fixed batches.
            fixed = np.empty(len(a))
            for j in range(0,len(a),256):
                sl=slice(j,j+256)
                pair_gaps = abs(feat[a[sl]]-feat[b[sl]])/d
                fixed[sl] = 1 - two_point_penalty(pair_gaps).sum(axis=2).max(axis=1)/length
            all_edges = EdgeSet(length, full_edges(length))
            frac = np.empty(len(a))
            for k, (i,j) in enumerate(zip(a,b)):
                prev = recorded.get((target, int(i), int(j)))
                if prev is None:
                    penalties = two_point_penalty(abs(lengths[i]-lengths[j])/d)
                    frac[k] = upper_bound(length, all_edges.fractional(penalties), penalties)
                else:
                    frac[k] = prev
                    joined += 1
            if (frac > fixed+1e-12).any():
                raise ArithmeticError("assignment must dominate every integral matching")
            tree, grid, anchor = [_evaluate_batch(lengths, a, b, length, d, k, GRID) for k in (0,1,2)]
            for tau in (.5,.6,.8):
                multi = np.minimum(np.minimum(tree,grid),anchor) < tau
                fr,fix = frac<tau,fixed<tau
                counts = [np.count_nonzero(v) for v in
                          (fix,fr,grid<tau,tree<tau,anchor<tau,multi,multi&~fix,
                           multi&~fr,fr&~multi,multi|fr)]
                writer.writerow([target,length,tau,len(a),*counts])
    if joined != len(recorded):
        raise ValueError("some prior fractional measurements did not match a decoy model pair")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("inputs", type=Path, nargs="*")
    p.add_argument("--decoys", type=Path)
    p.add_argument("--tau", type=float, nargs="+", default=[.5, .6, .8])
    p.add_argument("--size", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--methods", choices=["baseline", "grid", "complete", "anchor"], nargs="+",
                   default=["baseline", "grid", "complete"])
    args = p.parse_args()
    if set(args.methods) == {"baseline"} or "baseline" not in args.methods:
        p.error("include baseline alongside at least one multiresidue method")
    if not args.inputs and args.decoys is None:
        p.error("supply pool archives or a decoy cache")
    if min(args.size, args.repeats) < 1 or not all(0 < t <= 1 for t in args.tau):
        p.error("invalid size, repeats or score cutoff")
    warmup()
    def pools():
        if args.decoys is not None:
            yield from load_decoys(args.decoys)
        for path in args.inputs:
            with np.load(path) as archive:
                coords = np.asarray(archive["coords"], dtype=float)
            if not 2 <= args.size <= len(coords):
                raise ValueError("insufficient or invalid requested stream size")
            order = np.random.default_rng(SEED).permutation(len(coords))[:args.size]
            length = coords.shape[1]
            d = max(.5,1.24*np.cbrt(length-15)-1.8) if path.stem == "T1284" else rna_scale(length)
            yield path.stem, coords[np.sort(order)], d, SEED

    with args.out.open("x", newline="") as out:
        writer = None
        for target, coords, d, seed in pools():
            for tau in args.tau:
                for rep in range(args.repeats):
                    modes = args.methods[rep % len(args.methods):] + args.methods[:rep % len(args.methods)]
                    decisions = {}
                    for mode in modes:
                        labels, row = benchmark(coords, d, tau, mode, seed)
                        decisions[mode] = labels
                        if writer is None:
                            columns = "target n length d tau repeat mode".split() + list(row)
                            writer = csv.DictWriter(out, columns, lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(dict(target=target, n=len(coords), length=coords.shape[1],
                                             d=d, tau=tau, repeat=rep, mode=mode, **row))
                        out.flush()
                    base = decisions["baseline"]
                    for labels in decisions.values():
                        if (np.any(labels[base == -1] != -1)
                                or np.any(labels[base == 1] != 1)
                                or np.any(labels[base == 0] == 1)):
                            raise AssertionError(f"inconsistent decisions for {target}, {tau}")


if __name__ == "__main__":
    main()
