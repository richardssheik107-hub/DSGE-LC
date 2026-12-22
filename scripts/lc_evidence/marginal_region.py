"""Can observed route shares be produced at all, before imposing a price or a policy?"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import marginal_screen as ms
from .record import (VERIFY,check_hashes,close,fingerprints,finish,months,private_directory,
                     read,require,write_json)

mr = ms.mr
OUT = VERIFY/'lc_evidence_marginal_region_20261223.json'
FILES = [*ms.FILES,Path(__file__).resolve()]
PLAN = dict(dates=['2023-01','2025-09'],rounding=5.,cases=ms.PLAN['cases'],
            windows={'main':28,'extension':33},tolerance=1.e-8,
            modes=['fixed','annual','annual_free_input'],
            note='Outer restrictions on observed shares. The active amount and contract mix '
                 'can change arbitrarily every month. Annual shares use future data. '
                 'A pass cannot demonstrate an equilibrium.')


def region(m,weights,wide):
    """s_i = offset_i + row_i (A/Q,T/Q,dm A/Q). No simulation or price inversion."""
    f = weights-m.ded*m.mix
    require(abs(weights.sum()-1)<1.e-12 and min(f)>0,'Annual weights')
    inv = f/m.slopes
    mass = inv/inv.sum()
    attenuation = float(mass@m.expo)
    offset = mass
    mat = np.column_stack([m.r0*(f-mass*(1-m.ded)),m.mix-mass,
                           (attenuation-m.expo)*inv])
    close(abs(mat.sum(0)).max(),0.,1.e-12)
    # Activity is shared proportionally. T<=tau Q allows zero unallocated output.
    k = m.usable
    scale = m.p.shock_scales[1]/(1.-m.p.shock_persistence[1])
    lo,hi = m.p.m_bar*np.expm1([-scale,scale])
    lim = [[-1.,0.,0.],[0.,-1.,0.],[0.,1.,0.],[-k*m.ded,1.,0.]]
    rhs = [-1/k,0.,m.tau,0.]
    # Relaxation permits any higher materials price, and a drop to zero.
    lim.append([-m.p.m_bar if wide else lo,0.,-1.])
    rhs.append(0.)
    if not wide:
        lim.append([-hi,0.,1.])
        rhs.append(0.)
    own = mat.copy()
    own[:,1] -= m.mix
    for i in range(3):
        lim.extend([-own[i],own[i]-np.array([k*f[i],0.,0.])])
        rhs.extend([offset[i],-offset[i]])
    return offset,mat,np.array(lim),np.array(rhs)


def miss(poly,q,rounding):
    c,M,l,b = poly
    total = q.sum()
    require(min(q)>rounding>=0 and q.shape==(3,),'Shares')
    # Favorable, independent intervals. Exact extrema for one coordinate.
    lower,upper = (q-rounding)/(total+rounding),(q+rounding)/(total-rounding)
    A = np.vstack([np.column_stack([l,np.zeros(len(l))]),
                   np.column_stack([M,-np.ones(3)]),np.column_stack([-M,-np.ones(3)]),
                   [0.,0.,0.,-1.]])
    d = np.r_[b,upper-c,c-lower,0.]
    coeff = np.array([0.,0.,0.,1.])
    opt = linprog(coeff,A_ub=A,b_ub=d,bounds=(None,None),method='highs',
                  options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
    require(opt.success,'Projection LP')
    y = opt.ineqlin.marginals
    check = max(float(max(A@opt.x-d)),float(max(y)),float(max(abs(y@A-coeff))),
                abs(float(y@d-opt.fun)))
    require(check<=PLAN['tolerance'],'Primal/dual')
    return max(0.,float(opt.fun)),check


def samples(m,q,seq):
    annual = {}
    for year in sorted(set(t[:4] for t in seq)):
        x = q[[t.startswith(year) for t in seq]].sum(0)
        annual[year] = x/x.sum()
    polies = {mode:{y:region(m,m.shares if mode=='fixed' else w,mode=='annual_free_input')
                    for y,w in annual.items()} for mode in PLAN['modes']}
    changes = []
    gap = 0.
    for t,x in zip(seq,q):
        v = {}
        for mode,items in polies.items():
            v[mode],check = miss(items[t[:4]],x,PLAN['rounding'])
            gap = max(gap,check)
        require(v['annual_free_input']<=v['annual']+PLAN['tolerance'],'Relaxation')
        changes.append(dict(month=t,**v))
    return changes,gap


def stats(series):
    def score(v):
        x = sorted(v)
        return dict(missed=sum(z>PLAN['tolerance'] for z in x),peak=max(x),
                    omit_best=x[-2],median=float(np.median(x)))
    return {key:score([v[key] for v in series]) for key in PLAN['modes']}


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==PLAN['cases'],'Design')
    for name,case in v['cases'].items():
        require(0<=case['check']<=PLAN['tolerance'],'Certificate')
        for key,n in PLAN['windows'].items():
            t = case[key]
            for value in t.values():
                require(0<=value['missed']<=n and
                        0<=value['median']<=value['omit_best']<=value['peak']<1,'Coverage')
            for met in ['missed','peak','median','omit_best']:
                require(t['annual_free_input'][met]<=t['annual'][met]+PLAN['tolerance'],'Nested')
    return v


def run(base,out):
    private_directory(out)
    ms.dm.sr.validate(read(ms.dm.sr.OUT))
    seq = months(*PLAN['dates'])
    tab = {w['month']:w for w in ms.dm.sr.cost.panel(base)}
    q = np.array([[float(tab[t][i+'_t']) for i in mr.rd.ROUTES] for t in seq])
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases={})
    rows = []
    for name in PLAN['cases']:
        m = mr.Margins(mr.design(name))
        record = {'check':0.}
        for key,n in PLAN['windows'].items():
            # Recompute annual weights separately per data window, including the partial year.
            changes,gap = samples(m,q[:n],seq[:n])
            rows.extend(dict(name=name,window=key,**w) for w in changes)
            record[key] = stats(changes)
            record['check'] = max(record['check'],gap)
        v['cases'][name] = record
    return finish(out,validate(v),{'relaxations.csv':rows})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.base,args.out)
    if args.publish:
        write_json(OUT,v)
