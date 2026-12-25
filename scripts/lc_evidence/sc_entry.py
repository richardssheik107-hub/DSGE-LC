"""Two announced months of additional self-run SC slots and/or rationed purchases."""
import argparse
from copy import copy
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np

from . import operating_tree as ot, sc_paths as sp
from .record import ROOT,digest,fingerprints,private_directory,read,require,write_json

DOC = ROOT/'references/lc_evidence_sc_entry_20261225.json'
PLAN = read(DOC)
FILES = list(dict.fromkeys([*ot.FILES,*sp.FILES,DOC,Path(__file__).resolve()]))


def operation(m,case,t,x,v):
    gain,cap = case[t]
    # Existing machinery becomes more productive only on unreserved hours.
    # Predetermined activity, its adjustment cost, fleet cost weights, and
    # feed units stay fixed. The marginal benefit of an extra hour changes.
    u = object.__new__(type(m))
    u.__dict__.update(vars(m))
    b = u.base_model = copy(m.base_model)
    b.other = m.other.copy()
    b.other[0] *= (1.+gain)
    z = u.recover(x,*ot.c.control(m,v))
    z['feed_sc'] = z['feed_sc']+m.usable*m.other[0]*gain*z['a_sc']
    z['settlement_error'] = np.zeros(len(x))
    if cap is not None:
        # Enforce purchase stationarity conditional on the shadow value.
        # This enters the current cash flow, resource row and next stock.
        before = z['raw_buy'][:,0]
        buy = np.where(before.real>cap,cap,before)
        end = x[:,25]+buy-z['raw_use'][:,0]
        charge = .5*m.feed0[0]*(m.kR*((buy-1.)**2-(before-1.)**2)
                                +m.kB*(end**2-z['raw_end'][:,0]**2))
        z['raw_buy'][:,0] = buy
        z['raw_end'][:,0] = end
        for k in ('raw_cost','line_expense','dispatch_cost','cq'):
            z[k] += charge
        flow = charge/z['bond_price']
        z['next_bonds'][:,1] -= flow
        z['next_bonds'][:,3] += flow
        z['raw_bond_sum'] -= flow
    return z


def engine():
    # The same tree Jacobian/elimination algorithm as section 193, with the
    # new current and child operations replacing the earlier mica experiment.
    d = dict(vars(ot),operation=operation)
    for k in ('evaluate','eliminate','update','improve'):
        fn = getattr(ot,k)
        d[k] = FunctionType(fn.__code__,d,k,fn.__defaults__)
    return SimpleNamespace(**{k:d[k] for k in ('improve','evaluate')})


def state(m,sign):
    x = m.base[None].copy()
    x[:,:4] += m.eps[sign]*m.p.shock_scales
    return x


def rule(base,old,root,bank):
    m,f,info = sp.frozen(base,old,root,bank,'separate')
    require(getattr(m,'link',0.)==0. and m.kR==m.kB and m.factor==4 and
            np.all(m.eps[::2,:3]==m.eps[1::2,:3]),'Reference rule')
    return m,f,info


def solve(base,old,root,bank,out,sign,resume):
    folder = out/str(sign)
    if not resume or not folder.exists():
        private_directory(folder)
    require(not (folder/'solve.json').exists(),'Complete')
    m,f,info = rule(base,old,root,bank)
    e = engine()
    meta = dict(plan=PLAN,sha256_lf=fingerprints(FILES),sign=sign,**info)
    jets = f.adjusted.__globals__['jets']
    full = sp.rp.fp.a.prior.pa.qp.frozen_class(jets)(m,False)
    cheap,guess = [ot.rule(m,ot.c.tangent_policy(m,full,degree=k)) for k in (3,2)]
    tail = ot.rule(m,f)
    x = state(m,sign)
    warm = [ot.c.encode(m,*f.adjusted(x)[:2])]
    y = m.successors(x,f(x))[0,::2]
    warm.append(ot.c.encode(m,*f.adjusted(y)[:2]))
    rec = {}
    for tag,case in PLAN['calendars'].items():
        path = folder/(tag+'.npz')
        if not (resume and path.with_suffix('.json').exists()):
            v,prep = e.improve(m,cheap,guess,x,case,warm,PLAN['iterations'][0])
            v,log = e.improve(m,tail,guess,x,case,v,PLAN['iterations'][1],1.e-10,1.e-8)
            with path.open('xb') as h:
                np.savez(h,now=v[0],next_month=v[1])
            write_json(path.with_suffix('.json'),dict(meta=meta,tag=tag,sha=digest(path),
                                                      preparation=prep,trace=log))
        r = read(path.with_suffix('.json'))
        require(r['meta']==meta and r['tag']==tag and r['sha']==digest(path),'Checkpoint')
        rec[tag] = digest(path.with_suffix('.json'))
        print(sign,tag,len(r['trace']),max(r['trace'][-1]['raw']),flush=True)
    write_json(folder/'solve.json',dict(meta=meta,records=rec))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','root','bank','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--sign',type=int,required=True,choices=PLAN['controls'])
    p.add_argument('--resume',action='store_true')
    solve(**vars(p.parse_args()))
