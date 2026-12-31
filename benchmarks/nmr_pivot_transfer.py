"""Measure source-bound pivot transfer across all disjoint NMR depositions."""
import argparse
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from benchmarks.md_adk_pivots import fits,farther,lcm
from benchmarks.nmr_archive_summary import read_records


def study(args):
    grouped=defaultdict(list)
    for row in read_records(args.bounds):
        if row['kind']=='native':
            grouped[row['target']].append(row)
    with args.output.open('x') as stream:
        w=csv.writer(stream,lineterminator='\n')
        w.writerow('target scale models pivots pivot_count pivot_to_other query_pairs direct_A direct_R forward_A reverse_R extra_A extra_R combined_open'.split())
        for target,data in sorted(grouped.items()):
            distance={}
            for row in data:
                a,b=map(int,(row['a'],row['b']))
                n,d=map(int,(row['lower_num'],row['lower_den']))
                u,e=map(int,(row['upper_num'],row['upper_den']))
                den=lcm(lcm(d,e),5)
                far=den-u*(den//e);near=den-n*(den//d)
                if not 0<=far<=near<=den:raise ValueError('inconsistent interval')
                distance[a,b]=(far,near,den)
            models=sorted({k for key in distance for k in key})
            if set(distance)!=set(combinations(models,2)):raise ValueError('incomplete NMR roster')
            # Models first, middle, and last in file order are selected without scores.
            for pivot_count in (1,3,5):
                if len(models)<pivot_count+2:continue
                if pivot_count==1:pivots=[models[0]]
                else:pivots=[models[(i*(len(models)-1))//(pivot_count-1)] for i in range(pivot_count)]
                others=[x for x in models if x not in pivots]
                A=R=fwd=rev=new_A=new_R=U=0
                for x,y in combinations(others,2):
                    lo,hi,d=distance[x,y]
                    direct_yes=5*hi<=d;direct_no=5*lo>d
                    pos=neg=False
                    for p in pivots:
                        xl,xh,dx=distance[tuple(sorted((x,p)))]
                        yl,yh,dy=distance[tuple(sorted((y,p)))]
                        base=lcm(dx,dy)
                        xl,xh,yl,yh=xl*(base//dx),xh*(base//dx),yl*(base//dy),yh*(base//dy)
                        pos|=fits(xh,yh,base//5)
                        neg|=farther(xl,yh,base//5) or farther(yl,xh,base//5)
                    if (pos and (direct_no or neg)) or (neg and direct_yes):
                        raise ValueError('incompatible certificates')
                    A+=direct_yes;R+=direct_no;fwd+=pos;rev+=neg
                    new_A+=pos and not direct_yes;new_R+=neg and not direct_no
                    U+=not (direct_yes or direct_no or pos or neg)
                w.writerow([target,args.scale,len(models),' '.join(map(str,pivots)),pivot_count,
                            len(pivots)*len(others),len(others)*(len(others)-1)//2,A,R,fwd,rev,new_A,new_R,U])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bounds',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--scale',choices=['standard','fixed2'],required=True)
    study(p.parse_args())
