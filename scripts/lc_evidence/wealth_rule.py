"""Test a two-center price and portfolio rule without transferring any realized wealth."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import reserved_precision as rp, wealth_center as wc
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

rr = rp.rr
rat = rr.base.rat
FILES = list(dict.fromkeys([*rp.FILES,rp.OUT,Path(wc.__file__).resolve(),Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_wealth_rule_20261220.json'
PLAN = dict(case=26,offset=wc.SHIFT,interval=[.07,.13],settlement_steps=3,seed=202612200478,
            unselected=16,length=90,blocks=3,block_months=23,draws=24,
            note='Smoothstep of inherited I debt distance, common three-step settlement. '
            'Use original initial conditions throughout. Include all failures and stopping points.')


def mix(distance):
    lo,hi = PLAN['interval']
    u = np.clip((distance-lo)/(hi-lo),0.,1.)
    return u**2*(3.-2.*u)


def coords(f,x):
    z = np.ones((len(x),f.dim))
    z[:,:-1] = ((x-f.base)/f.widths)[:,rat.jets.KEEP]
    ke = x[:,6]+x[:,9:11]@f.p.ramp_weights
    z[:,5] = f.k0*(1-f.k0/ke)/f.widths[6]
    w = f.widths[12:14]
    orig = z[:,11:13]+f.base[f.hslice]*(f.base[f.findex]-x[:,f.findex,None])/w
    extra = (x[:,f.hslice]-f.base[f.hslice])/w
    return z,w,orig,extra


class TwoCenter:
    """Units are converted before aggregation. Budgets and successors use one set of controls."""
    def __init__(self,m,low):
        self.m = m
        self.primary = rat.Frozen(m,True)
        self.secondary = rat.Frozen(low,True)
        require(low.p==m.p and np.allclose(m.base[[0,1,2,3,4,5,6,7,8,9,10,11,16,17,18,19]],
            low.base[[0,1,2,3,4,5,6,7,8,9,10,11,16,17,18,19]],rtol=0,atol=1e-14)
            and np.allclose(m.base[12:14]-low.base[12:14],[wc.SHIFT,-wc.SHIFT],rtol=0,atol=1e-14),
            'Different primitive model or anchor')

    def adjusted(self,x):
        rho = mix(self.m.base[12]-x[:,12])
        y = np.zeros((len(x),self.m.npositive))
        h2 = np.zeros((len(x),2))
        errors = np.zeros_like(h2)
        price = x[:,self.m.findex].copy()
        sources = []
        for f,weights in ((self.primary,1-rho),(self.secondary,rho)):
            take = weights>0
            if np.any(take):
                sources.append((f,take,weights[take],*coords(f,x[take])))
        old = x[:,self.m.findex]
        for _ in range(PLAN['settlement_steps']):
            update = np.zeros(len(x))
            for f,t,w,z,_,u,v in sources:
                z[:,11:13] = u+v*(price[t]-old[t])[:,None]
                update[t] += w*f.c0.spot*(1+f.evaluate(z,True)[:,0])
            price = update
        for f,t,w,z,_,u,v in sources:
            z[:,11:13] = u+v*(price[t]-old[t])[:,None]
            vals = f.evaluate(z)
            y[t] += w[:,None]*f.positive_anchor*(1+vals[:,:f.npositive])
            h2[t] += w[:,None]*(vals[:,f.npositive:]+f.base[f.hslice])
        for f,t,w,z,unit,u,v in sources:
            err = abs((z[:,11:13]-u-v*(y[t,4]-old[t])[:,None])*unit)
            errors[t] = np.maximum(errors[t],err)
        return y,np.column_stack((h2,-h2.sum(axis=1))),errors

    __call__ = rat.Frozen.__call__


def new_tapes():
    rng = np.random.default_rng(PLAN['seed'])
    fresh = rng.integers(16,size=(PLAN['unselected'],PLAN['length']))
    blocks = rng.integers(16,size=(PLAN['draws'],PLAN['blocks']))
    slow = np.repeat(blocks,PLAN['block_months'],axis=1)
    return [('fresh',1,fresh),('persistent',1,slow)]


def frozen(folder,second):
    first,other = folder/'order7.npz',second/'order7.npz'
    require(digest(first)==rp.reference()['weights']['7'],'Expected original R26 weights')
    m = rr.guard.engine().load(first)
    low = wc.engine().load(other)
    f = TwoCenter(m,low)
    return m,f,dict(ordinary=digest(first),additional=digest(other),
              original=f.primary.meta,low=f.secondary.meta,
              initial=m.base.tolist(),new_center=low.base.tolist())


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['policy']['ordinary']==rp.reference()['weights']['7'],'Identity')
    sets = rr.fixed_tapes()+new_tapes()
    require([k for k,_,_ in sets]==list(v['paths']),'Missing group')
    for name,_,tape in sets:
        t = v['paths'][name]
        require(t['requested']==tape.size==t['attempted']+t['after_stop']
                and t['attempted']==t['passed']+t['failed_rows']==t['audited']+t['domain_stops']
                and bool(t['failed_paths'])==bool(t['failed_rows'])==(t['first'] is not None),'Loss')
        if not t['failed_rows']:
            require(t['peak']<=rr.PLAN['limit'] and t['minimum_slack']>0 and
                    t['settlement']<=rr.PLAN['settlement'] and not t['after_stop'],'Gate')
    require(v['common']['n']==107 and v['old_failures']['n']==59,'Reference visits')
    require([s['t'] for s in v['direct']]==rr.PLAN['direct'] and
            all(s['branches']==256 for s in v['direct']),'Order branches')
    require(v['passed']==(not v['common']['failed'] and not any(
        t['failed_rows'] for t in v['paths'].values()) and all(
        s['absolute']<=rr.PLAN['limit'] for s in v['direct'])),'Result')
    return v


def run(folder,second,archive,out):
    target = private_directory(out)
    sig = fingerprints(FILES)
    ref = rp.reference()
    m,f,policy = frozen(folder,second)
    sample = rp.sample(archive,ref)
    xs = np.array([u['state'] for u in sample])
    paired = rp.evaluate(m,f,xs,sample,'two_center')
    a = rp.summarize(paired)
    b = rp.summarize([u for u in paired if u['bad']])
    print('common',a,b,flush=True)
    tapes,direct,raw = [],[],[]
    paths = {}
    for name,initial,tape in rr.fixed_tapes()+new_tapes():
        tapes.extend(dict(group=name,path=i,initial=initial,tape=json.dumps(u.tolist()))
                     for i,u in enumerate(tape))
        paths[name] = t = rr.follow(m,f,name,initial,tape,raw,direct)
        print(name,t['peak'],t['first'],t['passed'],t['failed_rows'],t['after_stop'],flush=True)
    record = validate(dict(plan=PLAN,sha256_lf=sig,policy=policy,common=a,old_failures=b,
                      paths=paths,direct=direct,passed=not a['failed'] and not any(
                      t['failed_rows'] for t in paths.values()) and all(
                      s['absolute']<=rr.PLAN['limit'] for s in direct)))
    require(sig==fingerprints(FILES),'Source changed')
    return finish(target,record,{'common.csv':paired,'tapes.csv':tapes,'observations.csv':raw})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('folder','second','archive','out'):
        cli.add_argument('--'+arg,type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = vars(cli.parse_args())
    publish = opt.pop('publish')
    if any(opt.values()):
        require(all(opt.values()),'Specify all four paths')
        v = run(**opt)
        if publish:
            write_json(OUT,v)
    else:
        require(not publish,'Full rerun needed')
        v = validate(read(OUT))
    print(v['passed'])
