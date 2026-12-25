"""Change the timing of the demand primitive on isolated copies. Re-solve every local rule."""
import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from . import live_limits as lim,live_scale_score as score
from .record import (ROOT,VERIFY,require,read,write_json,private_directory,fingerprints,digest)

DOC = ROOT/'references/lc_evidence_live_timing_20261225.json'
P = read(DOC)
sc = lim.base
dem = sc.demand
FILES = list(dict.fromkeys([*lim.FILES,*score.FILES,score.OUT,DOC,Path(__file__).resolve()]))
PARENTS = [sc.CASES.index((0,kind,P['cost'],src)) for kind,src in product(P['stock'],P['proxies'])]
CASES = [(i,k,f) for i,k,f in product(PARENTS,P['designs'],P['families'])
         if k!='original' or f=='energy']
TARGET = [CASES.index((i,k,'energy')) for i in (16,6) for k in ('front','half')]


def loading(name,scheme,family):
    """Same primitive or same expected residual sum of squares with seasonal projection."""
    base = dem.scales()[name]
    if scheme=='original' or family=='fixed':
        return base
    dates = dem.CELL if name=='battery' else dem.PRE
    n = len(dates)-1
    controls = dem.design([{'month':x} for x in dates],'calendar')
    q = np.linalg.qr(controls)[0]
    def energy(w):
        kernel = sum(value*np.eye(n,n+2,k=2-i) for i,value in enumerate(w))
        return float(np.linalg.norm(kernel-q@(q.T@kernel)))
    return base*energy(P['designs']['original'])/energy(P['designs'][scheme])


def model(ix,params):
    i,scheme,family = CASES[ix]
    case = sc.CASES[i]
    m = sc.model(case,params)
    core = m.base if case[1]!='none' else m
    line = core.core.base_model
    sig = loading(case[-1],scheme,family)
    w = P['designs'][scheme]
    require(w[0]>0 and sum(w)==1 and min(w)>=0,'Recoverable signal')
    line.now,line.later,line.end = w
    line.primitive = (sig,*line.primitive[1:])
    line.p = replace(line.p,shock_scales=(sig*w[0],*line.p.shock_scales[1:]))
    line.p.validate()
    core.shock[0,0] = line.p.shock_scales[0]/line.scale[0]
    if m is not core:
        m.shock[:-1] = core.shock
    require(m.primitive[0]==sig and m.now==w[0] and m.p.shock_scales==line.p.shock_scales,'State')
    return m


def impulse(m,sol):
    x = m.shock[:,0]
    history = []
    for j in range(46):
        history.append(float(x[0]*m.scale[0]))
        x = sol['transition']@x
    news = np.r_[m.now,m.later,m.end,np.zeros(43)]*m.primitive[0]
    gap = float(abs(np.diff(history,prepend=0.)+.2*np.r_[0.,history[:-1]]-news).max())
    require(gap<=1e-10,'Dated demand impulse')
    return gap


def children(m,sol,extra):
    s,z = sc.s.evaluate(m,sol,np.zeros(m.ns))
    states = m.successors(s,z)[0]
    load = (states-sc.s.center(m,sol['holdings']))/m.scale
    np.testing.assert_allclose(load,m.signs@m.shock.T,rtol=0,atol=1e-11)
    np.testing.assert_allclose((states[:,0]-states[:,23])/m.now,
                               m.primitive[0]*m.signs[:,0],rtol=0,atol=1e-13)
    failed,slack,budgets,future = [],[],[],[]
    for j,v in enumerate(load):
        try:
            y,a,b = sc.child(m,sol,v,extra)
            future.append(y)
            budgets.append(a)
            slack.append(b)
        except (ValueError,ArithmeticError,RuntimeWarning) as e:
            failed.append([j,type(e).__name__])
    peak = None
    if not failed:
        f = {k:np.stack([c[k] for c in future],axis=1) for k in z}
        raw = m.conditions(s,z,f,False)
        require(np.isfinite(raw).all(),'Raw equations')
        peak = float(abs(raw).max())
    return dict(children=len(load),exceptions=failed,nonpositive=sum(b<=0 for b in slack),
                minimum=min(slack,default=None),budget=max(budgets,default=None),raw=peak,
                meets=not failed and min(slack)>0 and max(*budgets,peak)<=P['tolerance']['raw'])


def solve(ix,params):
    i = CASES[ix][0]
    m = model(ix,params)
    sol,r = m.select()
    extra = sc.CASES[i][1]!='none'
    if extra:
        M,checks = sc.b.derivatives(m,sol)
        checks.update(sc.b.directions(m,sol,M))
    else:
        M,checks = sc.s.screens(m,sol)
        M = np.vstack([M,M[6]@sol['transition']])
    risk = float(abs(sol['holdings']).max()/m.c0.q)
    require(max(r['linear'],checks['original'])<1e-8 and max(checks['support'],
            checks['covariance'])<1e-10 and checks.get('direction',0)<1.e-7 and
            checks.get('mapping',0)<1.e-6,'Linear acceptance')
    rec = dict(ok=True,sigma=m.primitive[0],ratio=risk,impulse=impulse(m,sol),
               direct=children(m,sol,extra),**r,**checks)
    z = dict(h=sol['holdings'],T=sol['transition'],G=sol['policy'],M=M,W=m.shock,signs=m.signs)
    return rec,z


def load(folder,ix):
    file = folder/f's{ix:02}.json'
    r = read(file)
    require(r['sha256_lf']==fingerprints(FILES) and r['trial']==list(CASES[ix]) and
            r['ix']==ix,'Timing source, case and identifier')
    if not r['ok']:
        return r,None
    f = file.with_suffix('.npz')
    require(r['artifact']==digest(f),'Changed portfolio')
    with np.load(f,allow_pickle=False) as a:
        z = dict(a)
    require(all(np.isfinite(w).all() for w in z.values()),'Finite controls')
    return r,z


def run(run,folder,reverse):
    out = private_directory(folder)
    config = sc.settings(run)
    order = TARGET+[i for i in range(len(CASES)) if i not in TARGET]
    for ix in (order[::-1] if reverse else order):
        file = out/f's{ix:02}.json'
        try:
            with np.errstate(all='raise',under='ignore'):
                r,z = solve(ix,config)
            f = file.with_suffix('.npz')
            with f.open('xb') as handle:
                np.savez_compressed(handle,**z)
            r['artifact'] = digest(f)
        except (ArithmeticError,RuntimeWarning,ValueError,RuntimeError,AssertionError,np.linalg.LinAlgError) as e:
            r = dict(ok=False,reason=type(e).__name__,message=str(e)[:240])
        write_json(file,dict(ix=ix,trial=list(CASES[ix]),sha256_lf=fingerprints(FILES),**r))
        print(ix,CASES[ix],r.get('sigma'),r.get('ratio'),r.get('direct',r.get('message')),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ['run','folder']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--reverse',action='store_true')
    run(**vars(p.parse_args()))
