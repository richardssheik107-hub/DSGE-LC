"""#751. Keep information timing, realization, and survey composition distinct."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import (dispatch_draw_shared as shared, dispatch_intent_clock as timing,
               dispatch_forecast_inputs as forecast, dispatch_plan_vintages as survey)
from .record import ROOT,read,require,write_json,fingerprints


REG=ROOT/'references/lc_evidence_dispatch_execution_clock_20261229.json'
PUBLIC=ROOT/'docs/validation'/REG.name
FILES=list(dict.fromkeys([*shared.FILES,*timing.FILES,*forecast.FILES,*survey.FILES,
                          survey.PUBLIC,Path(forecast.opening.__file__).resolve(),REG,Path(__file__).resolve()]))
DAYS=timing.DAYS
END=[12*int(d[:4])+int(d[5:]) for d in DAYS]
N={'all':22,'early':8,'joint':6,'q1':6,'other':16}


def signature():
    require(read(REG)['id']==751 and tuple(forecast.DAYS)==DAYS,'D calendar')
    return hashlib.sha256(json.dumps(fingerprints(FILES),sort_keys=True).encode()).hexdigest()


def cov(rows):
    a=rows-rows.mean(0)
    return (a[:,0]@a[:,1:])*(1.e4/len(a))


def collect(p,q,h):
    return np.column_stack((p,q,h,q-h))


def cross(blocks,months):
    """E[p_i r_j] - E[p_i]E[r_j] using compatible address pairs, all i,j."""
    n=len(months)
    require(len(blocks)==n and n>0 and all(a<b for a,b in zip(months,months[1:])),
            'Chronological selection')
    windows=[]
    for end,b in zip(months,blocks,strict=True):
        require(b.shape in ((64,4),(512,4)) and np.isfinite(b).all(), 'All D letters')
        windows.append(np.arange(end-(2 if len(b)==512 else 1),end+1))
    centered=[b-b.mean(0) for b in blocks]
    matrix=np.zeros((n,n,3))
    for i,line in enumerate(windows):
        for j,other in enumerate(windows):
            if i==j:
                matrix[i,j]=centered[i][:,0]@centered[i][:,1:]/len(centered[i])
            elif i<j:
                shared_months=np.intersect1d(line,other)
                if not len(shared_months):
                    continue
                matches=np.ones((len(blocks[i]),len(blocks[j])),bool)
                for d in shared_months:
                    a=(np.arange(len(blocks[i]))//(8**int(line[-1]-d)))%8
                    b=(np.arange(len(blocks[j]))//(8**int(other[-1]-d)))%8
                    matches &= a[:,None]==b[None,:]
                ia,ib=np.where(matches)
                require(len(ia)*8**len(shared_months)==matches.size,'Exact calendar product')
                matrix[i,j]=centered[i][ia,0]@centered[j][ib,1:]/len(ia)
                matrix[j,i]=centered[j][ib,0]@centered[i][ia,1:]/len(ia)
    mean=cov(np.stack([b.mean(0) for b in blocks]))
    expectation=mean+1.e4*(np.trace(matrix,axis1=0,axis2=1)/n-matrix.mean((0,1)))
    independent=np.array([1.e4*shared.exact([r[:,[0,i]] for r in blocks],months) for i in (1,2,3)])
    np.testing.assert_allclose(expectation,independent,rtol=0.,atol=1.e-10)
    return mean.tolist(),expectation.tolist()


def accuracy(q,h,modeled):
    delta=(modeled-q)**2-(h-q)**2
    total=float(delta.sum())
    require(abs(total)>1.e-14,'Nonzero excess error for share reporting')
    q1=np.array([d[5:]<='03' for d in DAYS])
    march=np.array([d[5:]=='03' for d in DAYS])
    return dict(q1=float(delta[q1].sum()/total),march=float(delta[march].sum()/total),
                difference=1.e4*total/len(delta))


def project(study,edition):
    data=forecast.load(study,edition)
    clock=timing.observed(study/'交付与存量_20261226')
    survey.verify(read(survey.PUBLIC))
    plans,dates,issues=survey.load(study)
    require(tuple(dates)==tuple(data['dates'])==DAYS,'Identical dated input order')
    y,h=data['actual'],data['plan']
    np.testing.assert_allclose(y[:,1],clock['steel'],rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(h,clock['plan'],rtol=0.,atol=1.e-12)
    q=y[:,1].copy()
    for i,d in enumerate(DAYS):
        require(clock['expanded'][i]==(issues[d]['old'] is not None),'Only flagged scope changes')
        if clock['expanded'][i]:
            q[i]=np.log(issues[d]['old'][0]/float(plans[d]['prior']))
    require(int(clock['expanded'].sum())==2,'Two original bridge observations')
    measured=collect(y[:,0],y[:,1],h)
    matched=collect(y[:,0],q,h)
    branches=[collect(b[:,0],b[:,1],p) for b,p in zip(data['branches'],data['branch_plan'],strict=True)]
    q1=np.array([d[5:]<='03' for d in DAYS])
    masks=dict(all=np.ones(22,bool),early=clock['early'],joint=clock['joint'],q1=q1,other=~q1)
    groups={}
    for label,mask in masks.items():
        ix=np.flatnonzero(mask)
        means,one=cross([branches[i] for i in ix],[END[i] for i in ix])
        up=mask & (y[:,2]>1.e-10)
        groups[label]=dict(n=len(ix),bridges=int(np.sum(clock['expanded'][ix])),
                           reported=cov(measured[ix]).tolist(),matched=cov(matched[ix]).tolist(),
                           means=means,shared=one,increases=int(up.sum()),
                           covered=int((up&(data['mean'][:,2]>1.e-10)).sum()))
    result=dict(id=751,source=signature(),groups=groups,
                scores={k:accuracy(x[:,1],h,data['mean'][:,1]) for k,x in
                        (('reported',measured),('matched',matched))})
    verify(result)
    return result

def verify(r):
    require(set(r)=={'id','source','groups','scores'} and r['id']==751 and
            r['source']==signature() and set(r['groups'])==set(N) and
            set(r['scores'])=={'reported','matched'}, 'Registered aggregate rows')
    for item in r['scores'].values():
        require(set(item)=={'q1','march','difference'} and
                all(type(v) in (int,float) and np.isfinite(v) for v in item.values()), 'Finite signed shares')
    for name,g in r['groups'].items():
        require(set(g)=={'n','bridges','reported','matched','means','shared','increases','covered'}
                and g['n']==N[name] and 0<=g['covered']<=g['increases']<=g['n']
                and 0<=g['bridges']<=2,'Subset sizes')
        for k in ('reported','matched','means','shared'):
            q,h,e=g[k]
            require(np.isfinite([q,h,e]).all() and abs(q-h-e)<1.e-9,'Output = planning + execution')
        require(g['reported'][1]==g['matched'][1] and
                (g['bridges'] or g['reported']==g['matched']),'Only realization changes with old scope')
    total,a,b=(r['groups'][k] for k in ('all','q1','other'))
    require(all(total[key]==a[key]+b[key] for key in ('n','bridges','increases','covered'))
            and total['bridges']==2,'Complete decomposition')
    return hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',type=Path)
    p.add_argument('--lab',type=Path)
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    require(len({bool(a.study),bool(a.lab),bool(a.edition)})==1 and
            (not a.publish or a.edition=='B'),'Private comparison or aggregate integrity')
    if a.lab:
        require(not a.lab.resolve().is_relative_to(ROOT),'Local receipts')
        data=project(a.study,a.edition)
        path=a.lab/f'clock751{a.edition}.json'
        if not path.exists():
            write_json(path,data)
        require(read(path)==data,'Stable local comparison')
        if a.edition=='B':
            require(read(a.lab/'clock751A.json')==data,'Paired editions')
            if a.publish and not PUBLIC.exists():
                write_json(PUBLIC,data)
            if PUBLIC.exists():
                require(read(PUBLIC)==data,'Unchanged aggregate')
        print(verify(data))
    else:
        print('Aggregates only',verify(read(PUBLIC)))
