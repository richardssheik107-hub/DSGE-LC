"""Joint support of calendar, output plan and four price/quantity statistics."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import schedule_calendar as cal
from .record import ROOT,VERIFY,read,rows,require,check_hashes,fingerprints,finish,private_directory,write_json

mc,rm = cal.mc,cal.mc.rm
DOC = ROOT/'references/lc_evidence_market_overlap_20261225.json'
OUT = VERIFY/'lc_evidence_market_overlap_20261225.json'
FILES = [*cal.FILES,cal.OUT,mc.OUT,DOC,Path(__file__).resolve()]
PLAN = read(DOC)
EPS = PLAN['tolerance']
KEY = ['s','label','design','start','path','weight']


def targets(base,night):
    actual,_ = rm.instruments(base,night/'后期核验A',night/'报价时点E',night/'调查扩展A/月度')
    groups = []
    j = np.arange(21)
    for panel in actual.values():
        values = [rm.statistics(panel)]
        for k in range(22):
            values.append(rm.statistics(panel,j[(j!=k)&(j+1!=k)]))
        groups.append(values)
    grid = np.array(groups)
    require(grid.shape==(28,23,11),'28 clocks x 23 omission choices')
    ref = rm.validate(read(rm.OUT))['market']['relaxed']
    np.testing.assert_allclose(grid.max((0,1)),ref['high'],rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(grid.min((0,1)),ref['low'],rtol=0.,atol=1.e-12)
    return grid


def support(grid,x):
    # Primal: nearest convex combination in maximum norm.
    g = grid.reshape(-1,len(x))
    n,d = g.shape
    A = np.vstack([g.T,-g.T])
    r = linprog(np.r_[np.zeros(n),1.],A_ub=np.c_[A,-np.ones(2*d)],b_ub=np.r_[x,-x],
                A_eq=np.r_[np.ones(n),0.][None],b_eq=[1.],method='highs')
    require(r.success,'Primal')
    # Dual: choose a linear contrast of l1 norm no larger than one.
    z = g-x
    u = linprog(np.r_[np.zeros(2*d),-1.],
                A_ub=np.vstack([np.c_[z,-z,np.ones(n)],np.r_[np.ones(2*d),0.]]),
                b_ub=np.r_[np.zeros(n),1.],bounds=[(0,None)]*(2*d)+[(None,None)],method='highs')
    require(u.success,'Dual')
    contrast = u.x[:d]-u.x[d:2*d]
    w = r.x[:n]
    gap = float(np.min((x-g)@contrast))
    err = float(np.max(abs(x-w@g)))
    require(w.min()>=-EPS and abs(w.sum()-1.)<EPS and np.abs(contrast).sum()<=1.+EPS
            and abs(gap-err)<=EPS and abs(err-r.fun)<=EPS and abs(gap+u.fun)<=EPS,
            'Dual and primal agreement')
    match = ((x>=grid.min(1))&(x<=grid.max(1))).all(1)
    return dict(distance=err,gap=gap,contrast=contrast.tolist(),
                nearest=float(np.max(abs(g-x),axis=1).min()),clocks=int(match.sum()),
                weights=[[int(i),float(w[i])] for i in np.flatnonzero(w>1.e-13)])


def scale(x,lo,hi):
    require(np.min(x)>0. and np.min(lo)>0. and np.all(hi>=lo),'Positive dispersions')
    return float(np.max(lo/x)),float(np.min(hi/x))


def event(r,obs):
    def check(c):
        a,b = float(r[c+'_early']),float(r[c+'_late'])
        change = a>0 and b<0 and b-a<=obs[c]['drop']
        return [change,change and float(r[c+'_error_early'])<0 and float(r[c+'_error_late'])<0]
    u,v = map(check,cal.CLOCKS)
    return u+v+[a and b for a,b in zip(u,v,strict=True)]


def combine(grid,market,schedules,obs):
    lo,hi = grid.min((0,1)),grid.max((0,1))
    rows_,hits = [],[]
    def index(r):
        return tuple(r[k] for k in KEY)
    table = {(index(r),r['version']):r for r in schedules}
    require(len(table)==len(schedules)==2*len(market),'Schedule pairing')
    for r in market:
        x = np.array([float(r[k]) for k in rm.PLAN['labels']])
        ok = bool(np.all((x[:4]>=lo[:4])&(x[:4]<=hi[:4])))
        a,b = scale(x[7:],lo[7:],hi[7:])
        item = dict(weight=float(r['weight']),s=int(r['s']),label=r['label'],design=r['design'],
                    start=int(r['start']),path=int(r['path']))
        flags = any(float(r[k])>0 for k in ['flag','post_flag'])
        detail = dict(**item,box=ok,lower=a,upper=b,ratio=a/b)
        for v in cal.VERSIONS:
            z = table.pop((index(r),v))
            flags |= z['flagged']=='True'
            for j,test in enumerate(event(z,obs)):
                detail[v+str(j)] = test
        detail['flag'] = flags
        if ok:
            hits.append(dict(**item,flag=flags,x=x[:4].tolist(),**support(grid[:,:,:4],x[:4])))
        rows_.append(detail)
    require(not table,'No unpaired schedules')
    return rows_,hits


def summarize(values,hits,w):
    records = [r for r in values if r['weight']==w]
    ok = [r for r in records if r['box']]
    match = [r for r in hits if r['weight']==w]
    require(len(match)==len(ok),'Every hit')
    tests = {k:[sum(r[k+str(i)] for r in ok) for i in range(6)] for k in cal.VERSIONS}
    return dict(weight=w,n=len(records),rect=len(ok),flagged=sum(r['flag'] for r in records),
                one_clock=sum(r['clocks']>0 for r in match),hull=sum(r['distance']<=EPS for r in match),
                single=sum(r['nearest']<=EPS for r in match),events=tests,
                scale=sum(r['ratio']<=1. for r in records),best=min(r['ratio'] for r in records),
                joint_scale=sum(r['ratio']<=1. for r in ok))


def validate(v):
    check_hashes(v,FILES)
    ref = mc.validate(read(mc.OUT))
    require(v['plan']==PLAN and len(v['summary'])==3,'Protocol')
    for w,r in zip(cal.WEIGHTS,v['summary'],strict=True):
        n = sum(d['stats']['joint'] for d in ref['reports'] if d['weight']==w)
        hits = [h for h in v['hits'] if h['weight']==w]
        require(r['weight']==w and n==len(hits)==r['rect'] and r['n']==2112 and
                0<=r['single']<=r['hull']<=n and 0<=r['joint_scale']<=min(n,r['scale']),
                'Nested sets')
        for a in hits:
            require(abs(a['gap']-a['distance'])<=EPS and 0<=a['distance']<=a['nearest']+EPS and
                    sum(abs(k) for k in a['contrast'])<=1.+EPS and
                    abs(sum(x for j,x in a['weights'])-1.)<=EPS,'Primal-dual gap')
    return v


def run(base,night,out):
    private_directory(out)
    grid = targets(base,night)
    main = mc.validate(read(mc.OUT))
    plan = cal.validate(read(cal.OUT))
    first = rows(night/'六组市场A/windows.csv',main['local_sha256']['windows.csv'])
    second = rows(night/'排产日历A/windows.csv',plan['local_sha256']['windows.csv'])
    require(len(first)==6336,'All windows')
    values,hits = combine(grid,first,second,plan['observed'])
    summary = [summarize(values,hits,w) for w in cal.WEIGHTS]
    unique = len({tuple(r[k] for k in KEY[:-1]) for r in hits})
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),summary=summary,hits=hits,unique=unique))
    return finish(out,v,{'paired.csv':values})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for k in ('base','night','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--publish',action='store_true')
    a = parser.parse_args()
    v = run(a.base,a.night,a.out)
    print(v['summary'],v['unique'])
    if a.publish:
        write_json(OUT,v)
