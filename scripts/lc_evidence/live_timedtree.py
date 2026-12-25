"""Finite conditional solutions after changing the timing of demand news, preserving its pre-window energy."""
import argparse
from pathlib import Path

import numpy as np
from . import live_timing as alt,live_gates as gate
from .record import (ROOT,require,read,write_json,digest,fingerprints,private_directory)

DOC = ROOT/'references/lc_evidence_live_timedtree_20261225.json'
P = read(DOC)
FILES = list(dict.fromkeys([*alt.FILES,*gate.files(380),*gate.files(375),DOC,Path(__file__).resolve()]))
lim,sc = alt.lim,alt.sc


def system(run,local,parts,timing,ix,mode,term):
    r,y = alt.load(timing,ix)
    i,k,f = alt.CASES[ix]
    require(r['ok'] and ix in alt.TARGET and k in ('front','half') and
            (i in (6,16)) and f=='energy','Frozen timing family')
    if mode=='near':
        t = object.__new__(gate.quota.Quota)
    else:
        require(mode=='free','Position rule')
        t = object.__new__(gate.floor.Floor)
    # Share the existing tree layout, not its old economic state or policy.
    gate.floor.Floor.__init__(t,run,local,parts,i,term)
    wrapper = alt.model(ix,sc.settings(run))
    if mode=='near':
        size = lim.sizes()['near','median']
        r2,z = lim.solve(wrapper,(i,'near','median'),size,lim.family(wrapper))
        t.kind,t.volume = 'near',r2['limit']
        t.var = r2['var']
    else:
        z = y
        t.var = r['variance']
    if t.extra:
        wrapper.base = wrapper.base.core
        t.clock = wrapper.base
        t.m = wrapper
    else:
        t.clock = t.m = wrapper.core
    t.h,t.policy = z['h'],z['G']
    t.center = sc.s.center(t.m,t.h)
    t.artifact,t.ix,t.mode = r['artifact'],ix,mode
    t.change = np.array([t.m.now*(r['sigma']-.01),t.m.primitive[1]-.01])
    t.unit = t.var/(t.m.c0.spot*t.m.c0.q)
    t.adjust = 1. if mode=='near' else max(1.,t.var/(t.m.risk_scale*t.m.c0.spot)**2)
    require(t.lam==1 and t.var>0 and t.m.nu==t.nu-6 and t.ns==t.m.ns and
            t.m.now==alt.P['designs'][k][0] and t.m.primitive[0]==r['sigma'] and
            t.m.p.shock_scales[0]==r['sigma']*t.m.now and
            abs(t.h.sum())<=1.e-12 and (mode!='near' or abs(t.h).max()<=t.volume+1e-12)
            and abs(t.policy[:,[3,14,15]]).max()<1.e-10,'Repriced tree')
    return t


def verify(t,x,v):
    d = len(v)-1
    cap = gate.co.root.levels(t,x,v)
    stock = gate.floor.review(t,x,v)
    errors = t.errors(x,v)
    tol = P['tolerance']
    isnear = t.mode=='near'
    risk = gate.quota.check(t,x,v) if isnear else []
    full,delta,room = 0.,0.,np.inf
    ratios = []
    trace = []
    for j,u in enumerate(v):
        lo,hi = np.inf,-np.inf
        minimum = np.inf
        for a in range(0,len(u),128 if j<d else 1024):
            s = slice(a,a+(128 if j<d else 1024))
            state = x[j][s]
            z = t.allocation(state,u[s])
            ratio = abs(z['h']).max(1)/z['q']
            lo,hi = min(lo,float(ratio.min())),max(hi,float(ratio.max()))
            minimum = min(minimum,float(z['physical'].min()))
            if j>=d:
                continue
            sl = slice(a*8,(a+len(state))*8)
            gap,free = gate.priced(t,state,u[s],v[j+1][sl],380 if isnear else 375)
            full = max(full,gap)
            room = min(room,free)
            # Reconstruct the AR queue directly from the states and the current news.
            m = t.m
            news = (state[:,0]-state[:,23])/m.now
            history = m.p.shock_persistence[0]*state[:,0]+m.later*news+state[:,24]
            nxt = x[j+1][sl].reshape(len(state),8,t.ns)
            delta = max(delta,float(abs(nxt[:,:,23]-history[:,None]).max()),
                        float(abs(nxt[:,:,24]-m.end*news[:,None]).max()),
                        float(abs(nxt[:,:,0]-history[:,None]-
                                  m.now*m.primitive[0]*m.eps[None,1::2,0]).max()))
        trace.append(dict(physical_min=minimum))
        ratios.append([lo,hi])
    def top(rows,key):
        return max(a[key] for a in rows)
    good = (max(top(cap,'gap'),top(stock,'stock_error'),max(errors['raw']),full)<=tol['raw']
            and max(errors['score'])<=tol['normalized'] and delta<=1e-11 and room>0
            and not any(a['bad'] for a in stock)
            and all(a['kkt']<=tol['raw'] and a['clearing']<=tol['clear'] and
                    a['transition']<=1.e-11 and a['collateral']>0 for a in risk))
    root,child = (t.allocation(x[k],v[k]) for k in range(2))
    levels = ['spot','forward','q','inv','physical','c']+(['down'] if t.extra else [])
    summary = {k:float(root[k][0]) for k in levels}
    summary['premium'] = float(child['spot'].mean()-root['forward'][0])
    return dict(cap=cap,stock=stock,other=trace,limits=risk,ratios=ratios,passed=bool(good),
                root=summary,full=full,errors=errors,room=room,transition=delta,
                expanded=16*(8**d-1)//7)


def inspect(t,folder,d):
    info = read(folder/'audit.json')
    require(info['sha256_lf']==fingerprints(FILES) and info['ix']==t.ix and
            info['closure']==t.closure and info['mode']==t.mode and info['depth']==d
            and info['source']==t.artifact,'Tree experiment')
    if 'artifact' not in info:
        require(not info['passed'],'Missing tree')
        return info,None
    f = folder/'solution.npz'
    require(info['artifact']==digest(f),'Tree hash')
    with np.load(f,allow_pickle=False) as a:
        np.testing.assert_array_equal(t.policy,a['G'])
        np.testing.assert_array_equal(t.h,a['h'])
        v = [a[f'v{j}'] for j in range(d+1)]
        for j,b in enumerate(t.state(v)):
            np.testing.assert_allclose(b,a[f'x{j}'],rtol=0,atol=1e-11)
    return info,v


def execute(run,local,parts,timing,out,ix,mode,term,last,resume):
    t = system(run,local,parts,timing,ix,mode,term)
    prior = None
    for d in range(1,last+1):
        where = out/f's{ix:02}'/mode/term/f'd{d}'
        if resume and (where/'audit.json').is_file():
            info,prior = inspect(t,where,d)
        else:
            private_directory(where)
            info = dict(sha256_lf=fingerprints(FILES),source=t.artifact,ix=ix,closure=term,
                        mode=mode,depth=d,limit=getattr(t,'volume',None),passed=False)
            try:
                with np.errstate(all='raise',under='ignore'):
                    x,prior = t.correct(d,prior)
                    check = verify(t,x,prior)
                f = where/'solution.npz'
                with f.open('xb') as w:
                    arrays = {k+str(j):z for k,arr in [('x',x),('v',prior)] for j,z in enumerate(arr)}
                    np.savez_compressed(w,h=t.h,G=t.policy,**arrays)
                info.update(artifact=digest(f),**check)
            except (ArithmeticError,ValueError,RuntimeWarning,RuntimeError,AssertionError,np.linalg.LinAlgError) as e:
                info.update(exception=type(e).__name__,detail=str(e)[:280])
            info['trace'] = t.trace
            write_json(where/'audit.json',info)
        print('Checked',ix,mode,term,d,info['passed'],info.get('errors',{}).get('limit'),
              info.get('detail','')[:140],flush=True)
        if not info['passed']:
            break


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('run','local','timing','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--parts',type=int,required=True)
    p.add_argument('--term',choices=P['terms'],required=True)
    p.add_argument('--ix',nargs='+',type=int,choices=P['entries'],default=P['entries'])
    p.add_argument('--mode',nargs='+',choices=P['modes'],default=P['modes'])
    p.add_argument('--last',type=int,choices=P['horizons'],default=4)
    p.add_argument('--resume',action='store_true')
    args = vars(p.parse_args())
    modes = args.pop('mode')
    for ix in args.pop('ix'):
        for mode in modes:
            execute(ix=ix,mode=mode,**args)
