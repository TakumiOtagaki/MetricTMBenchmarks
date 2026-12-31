"""Plot measured query costs for the GCAA archive and two prediction pools."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

MODES = ('scan', 'flat', 'box')
NAMES = {'scan': 'Vectorized scan', 'flat': 'Flat groups', 'box': 'Box tree'}
COLORS = {'scan': '#333333', 'flat': '#0072B2', 'box': '#C25C00'}


def merge_records(folder, output):
    query_rows, fit_rows = [], []
    for system in ['gcaa', 'R2454', 'T1284']:
        for split in (['random', 'last-block'] if system == 'gcaa' else ['random']):
            for tau in ([.8, .95] if system == 'gcaa' else [.8]):
                suffix = f'{split}_{tau:.2f}'
                name = f'gcaa_{suffix}' if system == 'gcaa' else system
                with (folder / f'{name}.csv').open() as f:
                    rows = list(csv.DictReader(f))
                if len(rows) != 9 or len({r['sha256'] for r in rows}) != 1:
                    raise ValueError(f'Incomplete query run or inconsistent labels: {name}')
                query_rows.extend(dict(system=system, **r) for r in rows)
                if system == 'gcaa':
                    with (folder / f'fit_{suffix}.csv').open() as f:
                        counts = next(csv.DictReader(f))
                    if counts['deferred'] != rows[0]['unresolved']:
                        raise ValueError('Refinement input differs from search output')
                    fit_rows.append(dict(system=system, split=split, tau=tau, **counts))
    for name, records in [('queries512', query_rows), ('query_refinement', fit_rows)]:
        with (output / f'{name}.csv').open('w') as f:
            writer = csv.DictWriter(f, records[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)


def plot(prefix_file, summary_file, output):
    with prefix_file.open() as f:
        prefixes = list(csv.DictReader(f))
    with summary_file.open() as f:
        rows = list(csv.DictReader(f))
    plt.rcParams.update({'font.family': 'STIXGeneral', 'font.size': 10, 'pdf.fonttype': 42,
                         'axes.spines.right': False, 'axes.spines.top': False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.3, 3.25), constrained_layout=True)
    for mode in MODES:
        data = defaultdict(list)
        for row in prefixes:
            if row['mode'] == mode:
                data[int(row['queries'])].append(float(row['cumulative_query_s']) + float(row['index_build_s']))
        x = sorted(data)
        a.plot(x, [np.median(data[k]) for k in x], label=NAMES[mode], color=COLORS[mode], lw=1.7)
    a.set(xlabel='Queries processed', ylabel='Index construction + search (s)', xlim=(0, 512),
          xticks=(0, 128, 256, 384, 512), ylim=(0, None))
    a.legend(frameon=False, loc='upper left')
    a.set_title('A   NumPy searches on GCAA', loc='left')
    targets = ('gcaa', 'R2454', 'T1284')
    for k, target in enumerate(targets):
        for offset, mode in zip([-.12, .12], ['flat', 'box']):
            selected = [r for r in rows if (r['system'] == target and r['split'] == 'random'
                        and float(r['tau']) == .8 and r['mode'] in ('scan', mode))]
            cold = {}
            for method in ('scan', mode):
                group = [r for r in selected if r['mode'] == method]
                if len(group) != 3:
                    raise ValueError('Expected one result for each of three repeats')
                cold[method] = [sum(float(r[c]) for c in ('index_build_s', 'db_encoding_s',
                                                          'query_encoding_s', 'query_s')) for r in group]
            speed = np.median(cold['scan']) / np.median(cold[mode])
            b.plot(speed, k+offset, 'o', color=COLORS[mode], markersize=6)
            b.annotate(f'{speed:.2f}×', (speed, k+offset), xytext=(6, 0),
                       textcoords='offset points', ha='left',
                       va='center', color=COLORS[mode])
    b.axvline(1., color='#777777', ls='--', lw=.8, zorder=0)
    b.set_yticks(range(3), ['GCAA\nRNA MD', 'R2454\nRNA models', 'T1284\nprotein models'])
    b.set_ylim(2.45, -.45)
    # The C++ short-chain scan applies only to the eight-site GCAA dataset.
    compiled = summary_file.with_name('compiled_queries.csv')
    if compiled.exists():
        with compiled.open() as f:
            fast = [float(r['total_s']) for r in csv.DictReader(f)
                    if r['split']=='random' and float(r['tau'])==.8]
        baseline = [float(r['query_s'])+float(r['db_encoding_s'])+float(r['query_encoding_s'])
                    for r in rows if r['system']=='gcaa' and r['mode']=='scan' and
                    r['split']=='random' and float(r['tau'])==.8]
        if len(fast)!=3 or len(baseline)!=3:
            raise ValueError('Incomplete specialized scan comparison')
        ratio=np.median(baseline)/np.median(fast)
        b.plot(ratio, -.12, marker='^', markersize=7, color='#704690')
        b.annotate(f'8-site C++ scan\n{ratio:.1f}×', (ratio,-.12), xytext=(-4,-2),
                   textcoords='offset points', ha='right',va='top', color='#704690',fontsize=8)
        b.set_xscale('log',base=2)
        b.set_xticks([.5,1,2,4,8,16],['0.5','1','2','4','8','16'])
        b.set_xlim(.48,max(24.,ratio*1.2))
    else:
        b.set_xlim(0, max(3.6, b.get_xlim()[1]*1.2))
    b.set_xlabel('Vectorized scan time / method time')
    b.set_title('B   Total time for 512 queries', loc='left')
    for ax in (a, b):
        ax.tick_params(direction='out', length=3)
    fig.savefig(output)
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('prefix_file', type=Path)
    ap.add_argument('raw_directory', type=Path)
    ap.add_argument('output_directory', type=Path)
    args = ap.parse_args()
    merge_records(args.raw_directory, args.output_directory)
    plot(args.prefix_file, args.output_directory / 'queries512.csv',
         args.output_directory / 'query_costs.pdf')
