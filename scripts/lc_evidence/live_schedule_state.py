"""Solve finite trees conditional on the announced plan/prior in the inherited schedule."""
import argparse
from pathlib import Path
from types import MethodType

import numpy as np

from . import live_announced as news,live_opening_verify as review
from .record import (ROOT,VERIFY,check_hashes,read,rows,digest,require,months,
                     fingerprints,write_json,private_directory)

DOC = ROOT/'references/lc_evidence_live_schedule_state_20261225.json'
P = read(DOC)
T = P['thresholds']
FILES = list(dict.fromkeys([*news.FILES,news.OUT,*review.FILES,DOC,Path(__file__).resolve()]))
op = review.src


def inherit(center,ratio):
    require(center.shape==(27,) and ratio>0. and np.isfinite(ratio),'Production ratio')
    x = center.copy()
    x[17] = ratio*center[4]
    return x


def state(t,v):
    x = [inherit(t.center,t.ratio)[None,:]]
    for u in v[:-1]:
        y = t.move(x[-1],t.allocation(x[-1],u))
        x.append(y.reshape(-1,t.ns))
    return x


def build(study,version,index):
    d,mode,term = P['steps'][index]
    t,prior = op.build(study,version,mode,term,d)
    require(abs(t.center[4]-t.m.c0.q)<=T['state'] and abs(t.center[4]-t.center[17])<=T['state']
            and t.m.k>0,'Plan state and surprise penalty')
    t.ratio = 1.
    t.state = MethodType(state,t)
    actual = t.errors(t.state(prior),prior)
    require(actual['limit']<=T['raw'],'No-change reference')
    return t,prior


def inputs(study,version):
    records = read(news.plan.OUT)
    check_hashes(records,news.plan.FILES)
    news.validate(read(news.OUT))
    market,signals,_,windows,n = news.books(study,version)
    source = study/'实据校核_20261225'/('排产'+version)/'issues.csv'
    data = [a for a in rows(source,records['local_sha256']['issues.csv'])
            if '2024-08'<=a['target']<='2026-06']
    require([a['target'] for a in data]==months('2024-08','2026-06'),'Observations')
    values = np.array([float(a['planned'])/float(a['prior']) for a in data])
    np.testing.assert_allclose(np.log(values),signals['total'],atol=1.e-12,rtol=0)
    windows['before_month'] = np.array([a['forecast'][:7]<a['target'] for a in data])
    require(int(windows['before_month'].sum())==n==3 and
            not (windows['before_month']&~windows['early']).any(),'Predetermined data')
    return values,market,windows


def save(t,prior,path,index,j):
    private_directory(path)
    r = dict(sha256_lf=fingerprints(FILES),source=t.artifact,origin=t.origin,index=index,row=j,
             ratio=t.ratio,passed=False)
    try:
        with np.errstate(all='raise',under='ignore'):
            x,v = t.correct(len(prior)-1,prior)
            result = op.diagnose(t,x,v)
        f = path/'solution.npz'
        with f.open('xb') as h:
            np.savez_compressed(h,**{k+str(i):a for k,w in (('x',x),('v',v)) for i,a in enumerate(w)})
        r.update(artifact=digest(f),**result)
    except (ArithmeticError,ValueError,RuntimeWarning,np.linalg.LinAlgError,AssertionError) as e:
        r.update(problem=type(e).__name__,detail=str(e)[:200])
    r['trace'] = t.trace
    write_json(path/'audit.json',r)
    print('Schedule',index,j,r['passed'],r.get('errors',{}).get('limit'),flush=True)


def run(study,out,index):
    ratios,_,_ = inputs(study,'A')
    t,prior = build(study,'A',index)
    for j,a in enumerate(ratios):
        t.ratio = float(a)
        f = out/f'c{index}'/f'm{j:02}'
        if (f/'audit.json').exists():
            r = read(f/'audit.json')
            check_hashes(r,FILES)
            require((r['index'],r['row'],r['ratio'],r['origin'])==(index,j,a,t.origin),'Resume')
            continue
        save(t,prior,f,index,j)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--index',type=int,choices=range(len(P['steps'])),nargs='+',required=True)
    a = p.parse_args()
    for i in a.index:
        run(a.study,a.out,i)
