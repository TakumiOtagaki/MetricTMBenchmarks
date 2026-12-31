"""Recompute the comparisons in Figure 2, Table 1 and Supplementary Table S3."""
import csv
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest

from benchmarks.full42_bench_audit import audit

ROOT = Path(__file__).resolve().parents[1] / 'results'
SEARCH = ROOT / 'full42-bench'
CERT = ROOT / 'full42'
STUDY = ROOT / 'extended_study'


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


class RevisionChecks(unittest.TestCase):
    def test_pair_ids(self):
        buf = StringIO()
        with redirect_stdout(buf):
            audit(SEARCH / 'pairs.csv.gz', CERT / 'certified.csv.gz')
        self.assertEqual(buf.getvalue(), (SEARCH / 'audit.csv').read_text())

    def test_search_and_verification(self):
        runs = rows(SEARCH / 'summary.csv')
        checks = rows(CERT / 'certified-summary.csv')
        polish = rows(SEARCH / 'polish.csv')
        for data in (runs, checks, polish):
            self.assertEqual(len(data), 42)
            self.assertEqual(len({r['target'] for r in data}), 42)
            self.assertEqual({r['target'] for r in runs}, {r['target'] for r in data})
        for r in runs:
            self.assertLess(int(r['k0']), int(r['k10']))
            self.assertEqual(int(r['pairs']), 11476)
        for data, prefix, expected in [
            (runs, 'k', [25218, 26653, 26962, 27034, 27046, 27051]),
            (polish, 'us', [25993, 26892, 27017, 27045, 27051, 27051]),
        ]:
            counts = [sum(int(r[prefix + str(k)]) for r in data) for k in range(11)]
            self.assertEqual(counts, expected + [27052] * 5)
        keys = ['shared', 'excluded', 'ordinary', 'reweighted', 'open']
        self.assertEqual([sum(int(r[k]) for r in runs) for k in keys],
                         [25139, 336230, 118, 1795, 118710])
        self.assertEqual([sum(int(r[k]) for r in checks) for k in 'ARU'], [27052, 454940, 0])
        times = [sum(float(r[k + '_cpu_s']) for r in runs) for k in ('us', 'direct', 'screen')]
        times.append(sum(float(r['cpu_s']) for r in checks) +
                     sum(float(r['extra_cpu_s']) for r in rows(CERT / 'completion.csv')))
        self.assertEqual([round(t, 2) for t in times], [1752.95, 37.23, 14.95, 5652.97])

    def test_long_rna_starts(self):
        pairs = rows(ROOT.parent / 'reports/kabsch-scaling/long.csv')
        self.assertEqual(len(pairs), 50)
        self.assertEqual([sum(float(r['US']) - float(r[key]) > .001 for r in pairs)
                          for key in ('single', 'five')], [24, 8])

    def test_paz_comparisons(self):
        row, = rows(STUDY / 'protein_replication/group_nearest_TM.csv')
        self.assertEqual(row['target'], '2L5D')
        self.assertEqual(row['tested_upper'], '157/200')
        self.assertEqual(int(row['excluded_at_upper']), 90 * 20)
        self.assertEqual(int(row['open_at_upper']), 0)

    def test_displayed_order(self):
        models = rows(STUDY / 'casp16_pose.csv')
        ranks = []
        for row in rows(STUDY / 'casp16_display_inversions_bracket.csv'):
            scores = {r['model']: float(r['official']) for r in models if r['target'] == row['target']}
            if row['target'] == 'R1264':
                self.assertEqual(len(scores), 206)
            pair = [scores[row['model_' + key]] for key in 'ab']
            self.assertEqual(pair, [float(row['displayed_' + key]) for key in 'ab'])
            ranks.append([1 + sum(s > score for s in scores.values()) for score in pair])
            self.assertEqual(row['b_excluded'], '1')
            self.assertGreater(float(row['lower_a']), int(row['tau_num']) / int(row['tau_den']))
        self.assertEqual(ranks, [[164, 162], [143, 144], [77, 74], [149, 148]])
