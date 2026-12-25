"""#430. Equal-weight demand news, hindsight segment bounds and prior LFP direction."""
import argparse
from pathlib import Path

import numpy as np

from . import live_joint_news as a, live_predemand as bridge
from .record import (ROOT, read, rows, months, require, check_hashes, private_directory,
                     fingerprints, write_json, finish)

FILES = list(dict.fromkeys([*a.FILES,*bridge.FILES,bridge.OUT,Path(__file__).resolve()]))
DATES = months(*a.P['dates'])
QUOTES = a.h.ref.panel.SPOTS
WINDOWS = ['early','initial','extension','clean']


def project(y,lo,hi):
    """Nearest normalized point on each line segment. Weights are evaluation devices."""
    require(y.shape==lo.shape==hi.shape and y.ndim==2 and np.isfinite([y,lo,hi]).all(),
            'Matched finite targets and endpoints')
    norms = (y**2).sum(0)
    require(norms.min()>0.,'Nontrivial zero forecasts')
    d = hi-lo
    q = (d*d/norms).sum(1)
    b = ((y-lo)*d/norms).sum(1)
    coef = np.divide(b,q,out=np.full_like(b,.5),where=q!=0.).clip(0.,1.)
    point = lo+coef[:,None]*d
    grad = ((point-y)*d/norms).sum(1)
    require((grad*(-coef)>=-1e-10).all() and (grad*(1.-coef)>=-1e-10).all(),
            'Optimality on [0,1]')
    return coef,point


def bounds(y,lo,hi):
    weights,point = project(y,lo,hi)
    scale = (y**2).sum(0)
    def loss(w):
        return float(np.sqrt((((w-y)**2).sum(0)/scale).mean()))
    relaxed = np.clip(y,np.minimum(lo,hi),np.maximum(lo,hi))
    require(loss(relaxed)<=loss(point)+1e-11 and loss(point)<=min(
            loss((lo+hi)/2.),loss(lo),loss(hi))+1e-11,'Nested attainable sets')
    return dict(bound=loss(point),mid=loss((lo+hi)/2.),separate=loss(relaxed),
                endpoints=int(((weights==0.)|(weights==1.)).sum()),
                outside=(np.abs(y-relaxed)>1e-12).sum(0).tolist(),
                impossible=int((np.max(np.abs(point-y),axis=1)>1e-12).sum())),weights


def pairs(z):
    require(z.shape==(len(z),8,4) and np.isfinite(z).all(),'Eight required siblings')
    minus,plus = z[:,:4],z[:,4:]
    d = plus-minus
    pos = (d>0.).reshape(-1,4)
    return minus.mean(1),plus.mean(1),dict(n=len(pos),positive=pos.sum(0).tolist(),
            both=int((pos[:,0]&pos[:,1]).sum()),mean=d.mean((0,1)).tolist())


def evaluate(y,z,plan):
    if not np.isfinite(z).all():
        return None,None
    lo,hi,signs = pairs(z)
    joint,w = bounds(y,lo,hi)
    pq,v = bounds(y[:,:2],lo[:,:2],hi[:,:2])
    estimates = {k:a.h.compare(y,e) for k,e in [('minus',lo),('plus',hi),('equal',(lo+hi)/2.)]}
    a.same(estimates['equal']['joint'],joint['mid'])
    a.same(pq['mid'],np.linalg.norm(estimates['equal']['relative'][:2])/np.sqrt(2.))
    notice = float(np.linalg.norm(plan-y[:,1])/np.linalg.norm(y[:,1]))
    return dict(signs=signs,estimates=estimates,joint=joint,pq=pq,notice=notice),np.column_stack([w,v])


def directional(y,z,selector):
    """Only publish counts. Never guess a missing or ambiguous sign."""
    require(len(y)==len(selector)==len(z),'Bridge size')
    if not np.isfinite(z).all() or not np.isin(selector,[-1,1]).all():
        return None
    lo,hi,_ = pairs(z)
    choose = np.asarray(selector)[:,None]>0
    arm,other = np.where(choose,hi,lo),np.where(choose,lo,hi)
    norm = (y**2).sum(0)
    require(norm.min()>0.,'Four nontrivial benchmarks')
    def loss(guess):
        score = ((guess-y)**2)/norm
        return np.column_stack([score,score.sum(1)])
    def wins(benchmark):
        return (loss(arm)<loss(benchmark)).sum(0).tolist()
    return dict(n=len(y),opposite=wins(other),equal=wins((lo+hi)/2.),
                agree=(arm*y>0.).sum(0).tolist())


def load_panel(directory,key,arm,plan,adaptive):
    folder = directory/(arm+str(key))
    r = read(folder/'audit.json')
    check_hashes(r,a.FILES)
    require(r['index']==key and r['arm']==arm,'Run identity')
    table = rows(folder/'siblings.csv',r['local_sha256']['siblings.csv'])
    z = np.full((len(DATES),8,4),np.nan)
    require(len(table)==z.shape[0]*z.shape[1],'Complete audit')
    for k,u in enumerate(table):
        i,j = divmod(k,8)
        require(u['month']==DATES[i] and int(u['branch'])==j and u['accepted'] in ('0','1'),
                'Full sibling grid')
        a.same(float(u['plan']),plan[i])
        a.same(float(u['capital']),adaptive[i] if arm=='capital_plan' else 0.)
        if u['accepted']=='1':
            z[i,j] = [float(u[f]) for f in a.fields]
            require(np.isfinite(z[i,j]).all(),'Finite accepted outputs')
        else:
            require(not any(u[f] for f in a.fields),'Failed row must be blank')
    s = r['stats']
    require(s['tries']==sum(int(u['attempts']) for u in table) and
            s['solved']==int(np.isfinite(z).all(2).sum()) and
            s['complete']==int(np.isfinite(z).all((1,2)).sum()),'Audit counts')
    return z,r

def run(study,directory,version):
    plan,targets,windows,_,adaptive,_ = a.h.inputs(study,version)
    certificate = bridge.validate(read(bridge.OUT))
    selection = bridge.inputs(study,version)
    require(list(selection)==months('2026-02','2026-06') and
            certificate['eligible']==len(selection),'Dates fixed before checking results')
    subset = [DATES.index(m) for m in selection]
    permit = list(selection.values())
    require(windows['early'][subset].all(),'Strictly earlier')
    cases,table = [],[]
    for key in a.P['cases']:
        for arm in a.P['arms']:
            z,r = load_panel(directory,key,arm,plan,adaptive)
            case = dict(index=key,arm=arm,stats=r['stats'],panels={},proxy=[])
            for name in WINDOWS:
                mask = windows[name]
                n = int(mask.sum())
                failure = n-int(np.isfinite(z[mask]).all((1,2)).sum())
                scores = []
                for quote in QUOTES:
                    result,w = evaluate(targets[quote][mask],z[mask],plan[mask])
                    require((result is None)==(failure>0),'No conditional sample')
                    if result is not None:
                        scores.append(result)
                    for i,k in enumerate(np.flatnonzero(mask)):
                        table.append(dict(index=key,arm=arm,window=name,quote='_'.join(quote),
                                month=DATES[k],pairs=int(np.isfinite(z[k]).all(1).sum()),
                                joint=None if w is None else w[i,0],pq=None if w is None else w[i,1]))
                case['panels'][name] = dict(n=n,failure=failure,scores=scores)
            case['proxy'] = [directional(targets[q][subset],z[subset],permit) for q in QUOTES]
            cases.append(case)
    return dict(sha256_lf=fingerprints(FILES),quotes=[list(q) for q in QUOTES],
                variables=a.fields,cases=cases),table


def validate(r):
    check_hashes(r,FILES)
    require(r['quotes']==[list(q) for q in QUOTES] and r['variables']==a.fields and
            [(c['index'],c['arm']) for c in r['cases']]==
            [(k,u) for k in a.P['cases'] for u in a.P['arms']],'Four fixed cases')
    for c in r['cases']:
        s = c['stats']
        require(184<=s['tries']<=368 and s['checked']==1168*(s['tries']-s['exceptions'])
                and s['twin_branches']==1168*s['other']
                and 8*s['complete']<=s['solved']==s['other']-s['twin_rejected']<=184
                and s['solved']<=7*23+s['complete'],'All choices and sign checks')
        require(list(c['panels'])==WINDOWS and len(c['proxy'])==4,'All windows and quotes')
        for panel,n in zip(c['panels'].values(),[22,13,9,15],strict=True):
            failed = panel['failure']
            require(panel['n']==n and max(0,n-s['complete'])<=failed<=min(n,23-s['complete'])
                    and len(panel['scores'])==(0 if failed else 4),'Preserve failed windows')
            for z in panel['scores']:
                signs = z['signs']
                require(signs['n']==4*n and 0<=signs['both']<=min(signs['positive'][:2])
                        and max(signs['positive'])<=4*n,'All other sign pairs')
                for key,dim in [('joint',4),('pq',2)]:
                    v = z[key]
                    require(0.<=v['separate']<=v['bound']+1e-10<=v['mid']+2e-10
                            and max(v['outside'])<=v['impossible']<=n and 0<=v['endpoints']<=n,
                            'Segment bound')
                    a.same(v['mid'],np.linalg.norm(z['estimates']['equal']['relative'][:dim])/np.sqrt(dim))
        for v in c['proxy']:
            if v is not None:
                require(v['n']==5 and set(v)=={'n','opposite','equal','agree'} and
                        all(0<=x<=5 for k in ['opposite','equal','agree'] for x in v[k]),'Counts only')
    return r


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    args = parser.parse_args()
    require(not args.archive.resolve().is_relative_to(ROOT) and not args.dest.resolve().is_relative_to(ROOT),
            'Keep local tables outside Git')
    result,table = run(args.study,args.archive,args.version)
    validate(result)
    finish(private_directory(args.dest),result,{'projection.csv':table})
    if args.public:
        write_json(a.OUT,result)
