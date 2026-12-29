"""#746. Weight, measurement-intercept and residual-space stresses, not estimation."""
import argparse
import itertools
from pathlib import Path

import numpy as np

from . import dispatch_local_release as prior
from .record import ROOT,read,require,write_json,fingerprints


REG=ROOT/'references/lc_evidence_dispatch_local_span_20261229.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_local_span_20261229.json'
FILES=[*prior.FILES,prior.PUBLIC,REG,Path(__file__).resolve()]
PLAN=read(REG)
DATES=prior.rank.DATES
EPS=.001
ALL=tuple(range(22))
SETS={'full':(ALL,), 'leave_one':tuple(itertools.combinations(ALL,21)),
      'leave_two':tuple(itertools.combinations(ALL,20)),
      **{key:(prior.rank.ROWS[key],) for key in ('without_q1','without_feb_mar')}}
GROUPS={'all':tuple(range(8)), 'no_gamma':tuple(range(7)),
        'production':(0,1,2),'inventory':(3,4)}


def signature():
    require(tuple(PLAN['parameters'])==prior.s.NAMES and PLAN['steps']==[.0005,.001] and
            PLAN['id']==746 and len(DATES)==22, 'Original panel and order')
    return prior.s.canonical(fingerprints(FILES))


def scaled(j,y,sd):
    n=len(y)
    require(j.shape==(n,4,8) and y.shape==(n,4) and sd.shape==(4,)
            and np.isfinite(sd).all() and sd.min()>0.,'Common positive SD')
    return j/(sd[None,:,None]*np.sqrt(n))


def remove(a):
    """Orthogonal projection of the fourth coordinate off a common level."""
    v=a.copy()
    v[:,3]-=v[:,3].mean(0)
    return v


def spectrum(j):
    a=j.reshape(-1,8)
    _,s,right=np.linalg.svd(a,full_matrices=False)
    require(s[-1]>s[0]*max(a.shape)*np.finfo(float).eps,'Degenerate original panel direction')
    return dict(smin=float(s[-1]),kappa=float(s[0]/s[-1]),
                loading=float(abs(right[-1,-1])),weak=int((s<EPS*s[0]).sum()))


def intercept(j):
    g=j[:,:,-1]
    e=np.sum(g*g)
    b=g[:,3]
    require(e>0. and np.dot(b,b)>0.,'Nonzero conditional sensitivity')
    return dict(energy_basis=float(b@b/e),energy_mean=float(len(b)*b.mean()**2/e),
                **{'raw_'+k:v for k,v in spectrum(j).items()},
                **{'removed_'+k:v for k,v in spectrum(remove(j)).items()})


def compare(j,y):
    out={}
    sd=y.std(0,ddof=1)
    for name,blocks in SETS.items():
        out[name]={}
        for rule in ('sample','fixed'):
            rows=[]
            for take in blocks:
                a,b=j[list(take)],y[list(take)]
                rows.append(intercept(scaled(a,b,b.std(0,ddof=1) if rule=='sample' else sd)))
            out[name][rule]={k:[min(r[k] for r in rows),max(r[k] for r in rows)] for k in rows[0]}
    return out


def span(j,delta):
    """Maximum share of squared discrepancies in a linear span, no coefficients fitted."""
    d=delta.ravel()
    require(np.isfinite(d).all() and np.dot(d,d)>0.,'Defined nonzero discrepancy')
    a=j.reshape(len(d),-1)
    u,s,_=np.linalg.svd(a,full_matrices=False)
    valid=s>max(a.shape)*np.finfo(float).eps*s[0]
    keep=valid & (s>=EPS*s[0])
    def share(mask):
        c=u[:,mask].T@d
        return float((c@c)/(d@d))
    return dict(rank=int(valid.sum()),retained=int(keep.sum()),share=share(valid),strong=share(keep))


def geometry(j,y,means,h):
    sd=y.std(0,ddof=1)
    a=scaled(j,y,sd)
    d=(y-means)/(sd*np.sqrt(len(y)))
    spans={}
    for label,b,g in [('raw',a,d),('removed',remove(a),remove(d))]:
        spans[label]={key:span(b[:,:,cols],g) for key,cols in GROUPS.items()}
    # Coordinate-wise outer envelope, not attainable by a single shared move in general.
    margin=np.sum(abs(j),axis=2)*h
    lower=np.maximum(0.,abs(y-means)-margin)
    return dict(spans=spans,joint=int(np.all(abs(y-means)<=.01,axis=1).sum()),
                possible=int(np.all(lower<=.01,axis=1).sum()),
                increases=int((y[:,2]>1.e-10).sum()),
                possible_increases=int(((y[:,2]>1.e-10)&(means[:,2]+margin[:,2]>1.e-10)).sum()),
                q_floor=float(100*np.sqrt(np.mean(lower[:,1]**2))),
                q_base=float(100*np.sqrt(np.mean((means[:,1]-y[:,1])**2))))


def project(study,lab,edition):
    code=signature()
    summary=read(prior.PUBLIC)
    prior.verify(summary)
    require(not summary['failed'] and read(lab/('screen735'+edition+'.json'))==summary,
            'No partial-panel results')
    rows=prior.signed(lab)
    data=prior.forecast.load(study,edition)
    y,means=data['actual'],data['mean']
    require(tuple(data['dates'])==DATES and means.shape==y.shape==(22,4),'Original D observations')
    items=[]
    for i,h in enumerate(PLAN['steps']):
        a=prior.matrix(rows,1-i,'total')[:,:4]
        stats=compare(a,y)
        if i==0:
            b=summary['implicit']['blocks']['primary']['standardized']
            np.testing.assert_allclose(stats['full']['sample']['raw_smin'][0],b['s_min'],rtol=1.e-9)
        outcomes={}
        for name in ('full','without_q1'):
            k=list(SETS[name][0])
            result=geometry(a[k],y[k],means[k],h)
            result['q_plan']=float(100*np.sqrt(np.mean((data['plan'][k]-y[k,1])**2)))
            outcomes[name]=result
        items.append(dict(h=h,sensitivity=stats,geometry=outcomes))
    result=dict(id=746,source=code,steps=items)
    verify(result)
    return result

def verify(result):
    require(set(result)=={'id','source','steps'} and result['id']==746 and
            result['source']==signature() and [v['h'] for v in result['steps']]==PLAN['steps'],
            'Aggregate step roster')
    for step in result['steps']:
        require(set(step)=={'h','sensitivity','geometry'} and set(step['sensitivity'])==set(SETS)
                and set(step['geometry'])=={'full','without_q1'}, 'Registered checks')
        for key,group in step['sensitivity'].items():
            require(set(group)=={'sample','fixed'},'Both scales')
            for stats in group.values():
                require(set(stats)=={'energy_mean','energy_basis'}|
                        {a+'_'+b for a in ('raw','removed') for b in ('smin','kappa','loading','weak')},
                        'Sensitivity fields')
                for k,(lo,hi) in stats.items():
                    require(np.isfinite([lo,hi]).all() and 0<=lo<=hi and (len(SETS[key])>1 or lo==hi)
                            and (k.endswith(('kappa','smin')) or hi<= (8 if k.endswith('weak') else 1.+1.e-10)),
                            'Finite ranges')
                for i in (0,1):
                    require(stats['energy_mean'][i]<=stats['energy_basis'][i]+1.e-10 and
                            stats['removed_smin'][i]<=stats['raw_smin'][i]+1.e-10,'Projection contraction')
        for key,v in step['geometry'].items():
            n=len(SETS[key][0])
            require(set(v)=={'spans','joint','possible','increases','possible_increases',
                             'q_base','q_floor','q_plan'} and set(v['spans'])=={'raw','removed'} and
                    0<=v['joint']<=v['possible']<=n and 0<=v['possible_increases']<=v['increases']<=n
                    and 0<=v['q_floor']<=v['q_base']<np.inf and 0<=v['q_plan']<np.inf,'Linear envelopes')
            for group in v['spans'].values():
                require(set(group)==set(GROUPS),'Fixed parameter groups')
                for name,r in group.items():
                    require(set(r)=={'rank','retained','share','strong'} and
                            0<=r['retained']<=r['rank']<=len(GROUPS[name]) and
                            0<=r['strong']<=r['share']+1.e-12<=1.+1.e-9 and
                            r['share']<=group['all']['share']+1.e-9,'Nested subspaces')
    return prior.s.canonical(result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',type=Path)
    p.add_argument('--lab',type=Path)
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    require(len({bool(a.study),bool(a.lab),bool(a.edition)})==1 and
            (not a.publish or a.edition=='B'),'Either private replay or aggregate')
    if a.lab:
        require(not a.lab.resolve().is_relative_to(ROOT),'Keep private files local')
        body=project(a.study,a.lab,a.edition)
        file=a.lab/f'span746{a.edition}.json'
        if not file.exists():
            write_json(file,body)
        require(read(file)==body,'Stable summary')
        if a.edition=='B':
            require(read(a.lab/'span746A.json')==body,'Both editions')
            if a.publish and not PUBLIC.exists():
                write_json(PUBLIC,body)
            if PUBLIC.exists():
                require(read(PUBLIC)==body,'Unchanged public result')
        print(verify(body))
    else:
        print('Aggregates only',verify(read(PUBLIC)))
