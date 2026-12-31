"""Plot four jointly superposed R2454 C3′ traces and residue-by-residue dispersion."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.md_common_quartet import matrix
from benchmarks.md_r2454_cover import MANIFEST


def draw(cache,folder):
    with MANIFEST.open() as f:
        roster=list(csv.DictReader(f))
    with (folder/'quartet_poses.csv').open() as f:
        records=list(csv.DictReader(f))
    models=[int(r['archive_id']) for r in records]
    index=[int(roster[int(r['i'])]['cache_index']) for r in records]
    with np.load(cache) as z:
        np.testing.assert_array_equal(z['model_id'][index],models)
        source=z['coords'][index]
    xyz=[]
    for coords,r in zip(source,records):
        den,rot=matrix([int(r[k]) for k in ['qx','qy','qz','qw']])
        trans=np.array([int(r[k]) for k in ['tx','ty','tz']])/int(r['translation_den'])
        xyz.append(coords@(rot.astype(float)/float(den))+trans)
    xyz=np.stack(xyz)
    mean=xyz.mean(axis=0)
    deviation=np.linalg.norm(xyz-mean,axis=-1)
    rms=np.sqrt((deviation**2).mean(axis=0))
    maximal=deviation.max(axis=0)
    centered=mean-mean.mean(axis=0)
    _,_,vt=np.linalg.svd(centered,full_matrices=False)
    # Orient once and use the same orthographic projection for every model.
    for k in range(2):
        if vt[k,np.argmax(np.abs(vt[k]))]<0:
            vt[k]*=-1
    projected=(xyz-mean.mean(axis=0))@vt[:2].T
    with (folder/'quartet_dispersion.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('site_1based','rms_to_mean_A','maximum_to_mean_A',*[f'Model_{i}_to_mean_A' for i in models]))
        for k in range(len(mean)):
            w.writerow((k+1,rms[k],maximal[k],*deviation[:,k]))
    palette=('#383838','#0072B2','#C24600','#008269')
    plt.rcParams.update({'font.family':'STIXGeneral','font.size':10,'pdf.fonttype':42,
                         'axes.spines.right':False,'axes.spines.top':False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.3,3.15),layout='constrained')
    for points,model,color in zip(projected,models,palette):
        ax.plot(*points.T,lw=1.,alpha=.87,marker='o',ms=2.,color=color,label=f'{model}')
    ax.set_aspect('equal')
    ax.set(xlabel='Projection 1 (Å)',ylabel='Projection 2 (Å)')
    ax.set_title('A   Four C3′ traces in one frame',loc='left')
    ax.legend(frameon=False,ncol=2,title='Model ID',fontsize=8,title_fontsize=8,loc='upper left',
              handlelength=1.4,handletextpad=.3,columnspacing=.8)
    sites=np.arange(1,len(mean)+1)
    bx.fill_between(sites,rms,maximal,color='#BDD7E7',alpha=.8)
    bx.plot(sites,maximal,color='#4685A5',lw=1.2,label='Maximum')
    bx.plot(sites,rms,color='#262626',lw=1.4,label='Root mean square')
    bx.set(xlim=(1,len(mean)),ylim=(0,None),xticks=[1,5,10,15,20,22],
           xlabel='Residue number',ylabel='Distance to the mean C3′ position (Å)')
    bx.legend(frameon=False,fontsize=8,loc='upper left')
    bx.set_title('B   Agreement at each residue',loc='left')
    fig.savefig(folder/'quartet.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    draw(args.cache,args.folder)
