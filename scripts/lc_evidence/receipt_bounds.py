"""Conditional transportation bounds on the timing of fixed-price receipts.

No monthly delivery is assigned as data. Six disclosed fixed prices may form
a closed set of potential suppliers only as an explicit scenario.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import order_timing as filing
from .record import (VERIFY,check_hashes,close,finish,fingerprints,measurement,
                     months,private_directory,read,require,write_json)

OUT = VERIFY/'lc_evidence_receipt_bounds_20261220.json'
FILES = list(dict.fromkeys([*filing.FILES,filing.OUT,Path(__file__).resolve()]))
# Apply conversion to the company amounts or both prices as described below.
MODES = {'tons_only':None,'comparable':(1.,1.,0.),'both_divided':(1.13,1.,0.),
         'market_only_divided':(1.13,1.13,0.),'five_percent':(1.,1.,.05)}
DAYS = months('2020-01','2021-12')
PLAN = dict(modes=list(MODES),allowed='Signing month through 2021-12. A separate Tianqi sensitivity permits Aug 2020 through Feb 2021 only. No cancellation rates, no uniform delivery, no equality between completed status and original tonnage.',
            precision='Annual tonnes +/-0.005 t, amounts +/-50 yuan, independent. Face values are scenario ceilings. K is nominal face amount per contracted tonne, tax and market basis scenarios kept separate.')


def matrix(contracts,annual,P,mode,window):
    entries = [(j,t) for j,c in enumerate(contracts) for t,d in enumerate(DAYS) if d>=c['signed']
               and (not window or '天齐' not in c['seller'] or '2020-08'<=d<='2021-02')]
    ix,tm = np.array(entries).T
    price = np.array([c['unit_cny'] for c in contracts])[ix]
    lag = tm-np.array([DAYS.index(c['signed']) for c in contracts])[ix]
    a,b = [],[]
    def add(w,y):
        a.append(w)
        b.append(y)
    for j,c in enumerate(contracts):
        add(ix==j,c['tonnes'])
    for yr in annual:
        z = (tm//12==yr['year']-2020).astype(float)
        mass = yr['fixed_t']
        add(z,mass+.005)
        add(-z,-mass+.005)
        if MODES[mode] is not None:
            scale,coef,spread = MODES[mode]
            money = yr['repricing_wan']
            # some weighted market cost within the stated measurement interval
            add(z*(P[tm]*(1-spread)-coef*price)/10000,scale*(money+.005))
            add(-z*(P[tm]*(1+spread)-coef*price)/10000,-scale*(money-.005))
    return np.asarray(a,dtype=float),np.asarray(b),ix,tm,lag


def optimize(A,b,c):
    opts = dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9)
    r = linprog(c,A_ub=A,b_ub=b,method='highs',options=opts)
    if r.status==2:
        s = linprog(b,A_ub=-A.T,b_ub=np.zeros(len(c)),A_eq=np.ones((1,len(b))),b_eq=[1.],
                    method='highs',options=opts)
        require(s.success and s.fun<-1e-8 and np.min(s.x@A)>=-1e-8 and min(s.x)>=-1e-10,'Alternative')
        return None,s.x,float(-s.fun)
    require(r.success,'LP')
    y = -r.ineqlin.marginals
    gap = abs(c@r.x+b@y)
    require(min(y)>=-1e-8 and min(A.T@y+c)>=-1e-8 and min(r.x)>=-1e-8 and
            max(A@r.x-b)<1e-6 and gap<1e-6,'Primal and dual')
    return r.x,y,float(gap)


def bounds(A,b,ix,tm,lag,mode,window):
    scenario = dict(mode=mode,shipment_window=window)
    records = []
    values = {}
    for name,mask in [('jan21',tm==12),('q1_21',(tm>=12)&(tm<=14)),('two_plus',lag>=2),
                      ('three_plus',lag>=3),('exactly_one',lag==1),('ton_months',lag)]:
        ends = []
        for sign in (1.,-1.):
            c = np.array(mask,dtype=float)*sign
            x,y,gap = optimize(A,b,c)
            records.append(dict(**scenario,metric=name,sign=sign,gap_or_separation=gap,dual=y.tolist(),
                                extreme_witness=[] if x is None else
                                [(int(ix[i]),int(tm[i]),float(x[i])) for i in np.where(x>1e-10)[0]]))
            if x is None:
                return dict(**scenario,feasible=False,separation=gap,values={}),records
            ends.append(float(x@mask))
        values[name] = ends
    return dict(**scenario,feasible=True,values=values,separation=None),records


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and [(z['mode'],z['shipment_window']) for z in v['cases']]==
            [(mode,k) for mode in MODES for k in [False,True]],'Settings')
    for z in v['cases']:
        d = z['values']
        if not z['feasible']:
            require(not d and z['separation']>0,'Separation')
            continue
        require(len(d)==6 and all(-1e-6<=lo<=hi+1e-6 for lo,hi in d.values())
                and d['two_plus'][0]>=2040.695-1e-6 and d['exactly_one'][1]<=6470.305+1e-6,'Chronology')
        if z['mode']!='tons_only':
            require(d['jan21'][0]>=v['independent'][z['mode']]-1e-5,'Jan lower bound')
    return v


def run(base,out):
    receipt = read(filing.OUT)
    filing.validate(receipt)
    data = receipt['procurement']
    lines = data['contracts']
    actual = data['annual']
    h = base/'第一阶段_产业依据与方程检验/研究复核'
    daily = measurement(h,'daily_local.csv','计算结果')
    P = np.array([np.mean([float(r['P']) for r in daily if r['P'] and r['date'][:7]==d]) for d in DAYS])
    require(min(P)>0 and np.isfinite(P).all() and len(lines)==6 and P[12]<min(P[13:]),'Quote series')
    detail,cases = [],[]
    low = {}
    for mode,w in MODES.items():
        if w is not None:
            scale,coef,spread = w
            # Lowest possible January tonnage using just the repricing identity.
            ceiling = max(t['unit_cny'] for t in lines)*coef
            h1,h2 = (1-spread)*P[12]-ceiling,(1-spread)*min(P[13:])-ceiling
            num = h2*(actual[1]['fixed_t']-.005)-scale*(actual[1]['repricing_wan']+.005)*10000
            low[mode] = float(max(0.,num/(h2-h1)))
        for branch in (False,True):
            t,records = bounds(*matrix(lines,actual,P,mode,branch),mode,branch)
            cases.append(t)
            detail.extend(records)
    v = validate(dict(sha256_lf=fingerprints(FILES),plan=PLAN,cases=cases,independent=low,
                      max_duality=max(r['gap_or_separation'] for r in detail if r['extreme_witness'])))
    return finish(private_directory(out),v,{'bounds.csv':detail})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    if opt.base or opt.out:
        require(opt.base and opt.out,'Full inputs')
        rec = run(opt.base,opt.out)
        if opt.publish:
            write_json(OUT,rec)
    else:
        require(not opt.publish,'Recompute first')
        rec = validate(read(OUT))
    for t in rec['cases']:
        print(t['mode'],t['shipment_window'],t['feasible'],t['values'].get('jan21'))
