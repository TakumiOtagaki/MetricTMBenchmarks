"""Reproduce the paired gains in Results 3.1 and Supplementary Section 4.1."""
import csv
import gzip
from itertools import combinations
from pathlib import Path
from statistics import median


def read_scores(name):
    path = Path(__file__).with_name(name + '.csv.gz')
    pairs = {}
    with gzip.open(path, 'rt') as stream:
        for row in csv.DictReader(stream):
            key = row['target'], int(row['i']), int(row['j'])
            if key in pairs:
                raise ValueError(f'Duplicate pair in {path}: {key}')
            pairs[key] = row
    return pairs


def main():
    ordinary = read_scores('scores')
    refined = read_scores('polish')
    targets = {key[0] for key in ordinary}
    expected = {(t, i, j) for t in targets for i, j in combinations(range(30), 2)}
    if len(targets) != 42 or ordinary.keys() != expected or refined.keys() != expected:
        raise ValueError('Expected all 435 pairs for each of the same 42 targets')
    for key in expected:
        if abs(float(ordinary[key]['US']) - float(refined[key]['US'])) > 1e-10:
            raise ValueError(f'US-align scores disagree for {key}')

    print('start,n,median_before,median_after,median_gain,gain_ge_005,gain_ge_010,'
          'gain_ge_005_and_final_lt_08')
    for start, rows, first, last in [('Kabsch', ordinary, '0', '10'),
                                     ('US-align', refined, 'US', 'US10')]:
        before = [float(row[first]) for row in rows.values()]
        after = [float(row[last]) for row in rows.values()]
        gains = [y - x for x, y in zip(before, after)]
        if min(gains) < -1e-10 or sum(y >= 0.8 for y in after) != 982:
            raise ValueError(f'Unexpected update or threshold count for {start}')
        print(start, len(gains), median(before), median(after), median(gains),
              sum(g >= .05 for g in gains), sum(g >= .10 for g in gains),
              sum(g >= .05 and y < .8 for g, y in zip(gains, after)), sep=',')


if __name__ == '__main__':
    main()
