# /// script
# requires-python = ">=3.9"
# dependencies = ["z3-solver==4.13.4.0"]
# ///
"""Exact checks for the small TM-score and GDT_TS examples in SI 6 and the workbook.

Run with: uv run --script benchmarks/verify_global_score_examples.py
"""
from fractions import Fraction
from itertools import combinations

import z3


def check(label, logic, constraints, expected):
    solver = z3.SolverFor(logic)
    solver.add(*constraints)
    result = solver.check()
    if result != expected:
        raise RuntimeError(f"{label}: expected {expected}, got {result}")
    return solver


def check_tm_example(discrepancy, score_constraints, score):
    # With d=1 the positive denominators are (1+u^2) and (1+v^2).
    u, v = z3.Reals("u v")
    first, second = 1 + u * u, 1 + v * v
    difference = first + second - 2 * score * first * second

    # A pose in 3D always satisfies this reverse triangle inequality.
    check("a higher TM-score", "QF_NRA",
          [*score_constraints, u >= 0, v >= 0, u + v >= discrepancy, difference > 0],
          z3.unsat)

    # Collinear segments aligned along +x realize (u, discrepancy-u) by a translation u.
    # Of two symmetric poses, request one in the right half of the interval.
    witness = check("an attaining translation", "QF_NRA",
                    [*score_constraints, 2 * u >= discrepancy, u <= discrepancy,
                     v == discrepancy - u, difference == 0], z3.sat)
    translation = witness.model().eval(u)
    print(f"TM-score, length difference {discrepancy}: attaining translation {translation.sexpr()}")


def check_gdt_example(offsets, witness_shifts):
    # The ordered collinear coordinates are x_i and y_i=x_i+b_i, with sorted b_i.
    # For ANY 3D pose, the internal-distance discrepancy |b_i-b_j| <= r_i+r_j.
    residuals = [z3.Real(f"r{i}") for i in range(len(offsets))]
    bounds = [r >= 0 for r in residuals]
    for i, j in combinations(range(len(offsets)), 2):
        bounds.append(residuals[i] + residuals[j] >= abs(offsets[i] - offsets[j]))

    cutoffs = (1, 2, 4, 8)
    counts = [z3.Sum([z3.If(r <= radius, 1, 0) for r in residuals]) for radius in cutoffs]
    attained = [[sum(abs(b - shift) <= radius for b in offsets) for radius in cutoffs]
                for shift in witness_shifts]
    best_counts = [max(column) for column in zip(*attained)]
    best_common_total = max(map(sum, attained))
    for radius, count, best in zip(cutoffs, counts, best_counts):
        check(f"more than {best} hits at {radius} Å", "QF_LRA", [*bounds, count > best], z3.unsat)
    check("a better common pose", "QF_LRA",
          [*bounds, z3.Sum(counts) > best_common_total], z3.unsat)

    n = len(offsets)
    print(f"GDT_TS, offsets {offsets}: counts {best_counts}, "
          f"{25 * sum(best_counts) / n:g} points, best common pose {25 * best_common_total / n:g}")
    return best_counts


def check_tm_enclosure(offsets, counts):
    # Unit length scale. Positive step heights multiply certified counts.
    def score(distance):
        return Fraction(1, 1 + distance * distance)

    edges = (0, 1, 2, 4, 8)
    upper = score(edges[-1]) + sum(
        (score(left) - score(right)) * count
        for left, right, count in zip(edges, edges[1:], counts)
    ) / len(offsets)
    identity = sum(score(offset) for offset in offsets) / len(offsets)
    if upper != Fraction(2309, 5525):
        raise RuntimeError(f"Unexpected upper bound from the four counts: {upper}")
    if not Fraction(401, 1000) < identity <= upper < Fraction(418, 1000):
        raise RuntimeError(f"Unexpected five-site interval: [{identity}, {upper}]")
    print(f"Five-site TM-score: identity scores {identity}, GDT counts imply at most {upper}")


if __name__ == "__main__":
    optimum = z3.Real("s")
    # Positive root of 16s^2-8s-1: the two segments have lengths 1 and 3.
    check_tm_example(2, [16 * optimum**2 - 8 * optimum - 1 == 0,
                         2 * optimum > 1, optimum < 1], optimum)
    check_tm_example(1, [], z3.RealVal("4/5"))
    offsets = (0, 0, 20, 25, 30)
    counts = check_gdt_example(offsets, (0, 25))
    check_tm_enclosure(offsets, counts)
    check_gdt_example((0, 4), (0, 2))
