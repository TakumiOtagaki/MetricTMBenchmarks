"""Join independently generated threshold proofs to identify the median deposition."""
import argparse
import csv
from pathlib import Path

from benchmarks.nmr_archive_summary import read_graph,read_records


def run(root,out):
    rows=list(read_records(root/'nmr_holdout_first_final.csv'))
    higher=read_graph(root/'nmr_median_query.csv.gz',
                      [root/'nmr_median_query_poses.csv',root/'nmr_median_query_cover.csv'])
    candidate,=read_records(root/'nmr_critical_median_candidate.csv')
    direct,=read_records(root/'nmr_median_candidate_source.csv')
    t=candidate['target']
    key=(t,'native',1,2)
    if set(higher)!={(r['target'],'native',1,2) for r in rows}:
        raise ValueError('unmatched deposits')
    if not (direct['target']==t and int(direct['accepted']) and int(candidate['low_milli'])==2002
            and int(candidate['high_milli'])==2003 and int(candidate['attempts'])>=1 and int(candidate['rotations'])>0):
        raise ValueError('invalid candidate bracket')
    if higher[key]=='R':
        raise ValueError('conflicting positive')
    higher[key]='A'
    before={r['target'] for r in rows if int(r['fixed_A'])==1}
    if any(int(r['fixed_U']) for r in rows):
        raise ValueError('missing comparison at 2 A')
    after={k[0] for k,state in higher.items() if state=='A'}
    if any(v=='U' for v in higher.values()) or after!=before|{t} or t in before:
        raise ValueError('unexpected transition')
    rank=(len(rows)+1)//2
    if len(rows)%2!=1 or len(before)!=rank-1 or len(after)!=rank:
        raise ValueError('does not identify the median')
    with out.open('x') as file:
        writer=csv.writer(file,lineterminator='\n')
        writer.writerow('deposits median_rank cutoff_num cutoff_den target positive_at_2000_milli positive_at_2002_milli positive_at_2003_milli low_milli_exclusive high_milli_inclusive'.split())
        writer.writerow([len(rows),rank,4,5,t,len(before),len(before),len(after),2002,2003])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.root,a.output)
