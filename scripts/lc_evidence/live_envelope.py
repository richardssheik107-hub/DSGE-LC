"""Adversarial feasibility of simultaneous observed monthly responses, with primal and dual witnesses."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import live_replay as low, live_opening_replay as higher
from .record import ROOT,VERIFY,read,require,finish,write_json,fingerprints,check_hashes,private_directory,digest

DOC = ROOT/'references/lc_evidence_live_envelope_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
T = P['tolerance']
EPS = P['solver_tolerance']
FILES = list(dict.fromkeys([*low.FILES,low.OUT,DOC,Path(__file__).resolve()]))
ADDED = list(dict.fromkeys([*higher.FILES,higher.OUT,*FILES]))


def certify(A,y,n,ids,w):
    require(np.isfinite([*n,*w]).all() and np.linalg.norm(n,1)<=1+T and min(w)>=-T and
            abs(w.sum()-1)<=T,'Invalid convex weights')
    # Correct only round-off in the two certificates before evaluating the bounds.
    w = np.maximum(w,0.)
    w = w/w.sum()
    n = n/max(1.,float(abs(n).sum()))
    residual = y-w@A[ids]
    upper = float(abs(residual).max())
    lower = max(0.,float(y@n-(A@n).max()))
    require(-T<=upper-lower<=T,'Primal-dual mismatch')
    atom = float(np.min(np.max(abs(A-y),axis=1)))
    box = max(0.,float(np.max(y-A.max(0))),float(np.max(A.min(0)-y)))
    require(box<=upper+T and lower<=atom+T,'Support nesting')
    return dict(lower=lower,upper=upper,atom=atom,box=box,normal=n.tolist(),
                indices=[int(k) for k in ids[w>0]],weights=w[w>0].tolist())


def project(A,y):
    """Chebyshev distance to conv(A). Epigraph LP with exact column separation."""
    require(A.ndim==2 and A.shape[1]==len(y) and len(A)>0 and
            np.isfinite(y).all() and np.isfinite(A).all(),'No missing observations')
    k = len(y)
    active = sorted(set([*A.argmax(0),*A.argmin(0)]))
    # n = u-v, sum(u+v)<=1, signed distance <= (y-X)n for every row.
    cost = np.r_[np.zeros(2*k),-1.]
    for it in range(130):
        if it==128:
            active = list(range(len(A)))
        diff = A[active]-y
        mat = np.vstack([np.column_stack([diff,-diff,np.ones(len(diff))]),np.r_[np.ones(2*k),0.]])
        z = linprog(cost,mat,np.r_[np.zeros(len(active)),1.],bounds=[(0.,None)]*(2*k)+[(None,None)],
                    method='highs-ds',options={'dual_feasibility_tolerance':EPS,
                                               'primal_feasibility_tolerance':EPS})
        require(z.success,'Support separator failed')
        n = z.x[:k]-z.x[k:-1]
        h = A@n
        j = int(h.argmax())
        if h[j]-y@n+z.x[-1]<=10*EPS:
            return certify(A,y,n,np.array(active),-z.ineqlin.marginals[:-1])
        require(j not in active,'LP stall')
        active.append(j)
    raise ValueError('Support bound not certified')


def score(history,actual,groups,scenario,price,quote,details):
    require(actual.shape==(14,4) and history.shape[1]==4 and len(history)%4096==0,
            'Empirical design')
    scale = np.sqrt((actual**2).mean(0))
    require(scale.min()>0,'Outcome scale')
    a,y = history/scale,actual/scale
    scores = {}
    for g in groups:
        cols = P['groups'][g]
        sample = np.ascontiguousarray(a[:,cols])
        trials = []
        for i,row in enumerate(y[:,cols]):
            point = project(sample,row)
            details.append(dict(scenario=scenario,price=price,quote=quote,group=g,index=i,**point))
            trials.append(point)
        l,u,s,b = (np.asarray([p[k] for p in trials]) for k in ('lower','upper','atom','box'))
        require(np.all((l>T)|(u<=T)),'Ambiguous boundary')
        scores[g] = dict(outside=int((l>T).sum()),box=int((b>T).sum()),
                         joint_only=int(((l>T)&(b<=T)).sum()),atom=int((s>T).sum()),
                         median=float(np.median(l)),peak=float(l.max()),rms=float(np.sqrt((l*l).mean())),
                         single=float(np.median(s)),max_gap=float(abs(u-l).max()))
    return dict(tree=scenario,price=price,quote=quote,count=len(history),scores=scores)


def high(study,version):
    audit = higher.report.validate(read(higher.report.OUT))
    other = read(higher.OUT)
    check_hashes(other,higher.FILES)
    for run in audit['runs']:
        if run['depth']!=5:
            continue
        m,b = run['mode'],run['term']
        t,_ = higher.op.build(study,version,m,b,5)
        path = study/'实据校核_20261225'/'期初B'/m/b/'d5'
        accepted,_ = higher.accepted(run,audit['marks'])
        for i,r in accepted:
            require(any(a['solution']==r['solution'] and a['tag']==r['tag'] for a in other['trials']),
                    'Untracked high opening')
            x,z,_ = higher.load_case(t,path/f'r{i:03}',r,5)
            value = higher.histories(t,x,z,4)['changes']
            yield m+'_'+b+'_'+r['tag'],r['solution'],value,r['tag']==higher.op.P['main']

def compute(study,version,dest,extend):
    private_directory(dest)
    frozen = low.validate(read(low.OUT))
    panel = low.data.panel(study)
    observed = {(s,b):low.observed(panel,s,b) for s,b in product(low.P['price'],low.P['quote'])}
    tags,rows,points,support = {},[],[],[]
    def check(tag,value,union=False):
        print(tag,len(value),flush=True)
        for (s,b),a in observed.items():
            main = (s,b)==('spot','close')
            if main or union:
                rows.append(score(value,a,list(P['groups']) if main else ['all'],tag,s,b,points))
    for case,r in zip(low.TRIALS,frozen['trials'],strict=True):
        name = '_'.join((low.SCHEDULE[case[0]],*case[1:]))
        pack,meta = low.evidence(study,version,case)
        require(meta['passed'] and meta['solution']==r['solution'],'#391 support')
        tags[name] = meta['solution']
        support.append(pack[0])
        if not extend:
            check(name,pack[0])
    names = {}
    if extend:
        for name,solution,value,main in high(study,version):
            tags[name] = solution
            support.append(value)
            if main:
                check(name,value)
        extras = [a for a in read(higher.OUT)['omitted'] if a['depth']==5]
        for a in extras:
            names[a['tag']] = names.get(a['tag'],0)+1
    check('expanded' if extend else 'pooled',np.vstack(support),True)
    return finish(dest,dict(sha256_lf=fingerprints(ADDED if extend else FILES),extend=extend,
                    sources=tags,omissions=names,tests=len(points),results=rows),{'proofs.csv':points})


def validate(r):
    check_hashes(r,ADDED if r['extend'] else FILES)
    require(len(r['sources'])>=12 and len(r['results'])>=4 and
            len(set(r['sources'].values()))==len(r['sources']),'Separate policy archives')
    for row in r['results']:
        vals = row['scores']
        require(row['count']%4096==0 and len(vals) in (1,len(P['groups'])),'Panel')
        for v in vals.values():
            require(0<=v['box']<=v['outside']<=v['atom']<=14 and v['outside']==v['box']+v['joint_only']
                    and 0<=v['max_gap']<=T and 0<=v['median']<=v['peak'] and
                    v['median']<=v['single']+T and v['outside']<=vals['all']['outside'],
                    'Support certificates')
    require(r['tests']==sum(14*len(a['scores']) for a in r['results']),'All endpoints')
    return r


def combine(first,second):
    a,b = validate(first),validate(second)
    require(not a['extend'] and b['extend'] and a['sources'].items()<=b['sources'].items(),'Nested models')
    for x,y in zip(a['results'][-4:],b['results'][-4:],strict=True):
        require((x['price'],x['quote'])==(y['price'],y['quote']),'Same quote')
        for k,s in x['scores'].items():
            z = y['scores'][k]
            require(z['outside']<=s['outside'] and z['rms']<=s['rms']+T,'Monotone relaxation')
    return dict(low=a,high=b)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],default='A')
    p.add_argument('--extend',action='store_true')
    p.add_argument('--prior',type=Path)
    p.add_argument('--public',action='store_true')
    opt = p.parse_args()
    result = validate(compute(opt.study,opt.version,opt.dest,opt.extend))
    if opt.extend:
        obj = combine(read(opt.prior/'audit.json'),result)
        if opt.public:
            write_json(OUT,obj)
