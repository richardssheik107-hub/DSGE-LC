"""Scale-free restrictions on single-factor throughput and dedicated toll reallocation."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import summer_routes as sr
from .record import (VERIFY,check_hashes,close,fingerprints,finish,months,private_directory,
                     read,require,write_json)

OUT = VERIFY/'lc_evidence_route_dimension_20261222.json'
FILES = [*sr.FILES,sr.OUT,Path(__file__).resolve()]
PLAN = dict(samples={'main':['2023-01','2025-04'],'extended':['2023-01','2025-09'],
                     'common':['2024-01','2025-09'],'same_year':['2024-01','2024-12']},
            rounding=5.,routes=list(sr.rc.ROUTES),scale='Monthly three-route output, no recycling. '
            'Each sign and each assignment can be chosen ex post. Conditional lower bounds only.')


def minimum(c,le,b,eq=None,rhs=None):
    c,a,r = np.array(c),np.asarray(le),np.array(b)
    result = linprog(c,A_ub=a,b_ub=r,A_eq=eq,b_eq=rhs,method='highs')
    if result.status==2:
        return None
    require(result.success and (a@result.x-r).max()<1e-7 and result.x.min()>=-1.e-8,'LP failed')
    y = result.ineqlin.marginals
    cost = float(r@y)
    gap = a.T@y-c
    if eq is not None:
        require(np.max(abs(eq@result.x-rhs))<=1.e-7,'Contrast')
        z = result.eqlin.marginals
        cost += float(rhs@z)
        gap += eq.T@z
    require(max(gap)<=1.e-7 and max(y)<=1.e-8,'Dual')
    close(cost,result.fun,1.e-7)
    return max(0.,float(result.fun))


def factor(q,groups,round_t=0.):
    """Min slab half-width, over zero-sum L1 normals, with group-specific intercepts."""
    require(q.shape==(len(groups),3) and np.min(q)>round_t>=0,'Volume')
    i,j = np.where(groups[:,None]==groups[None,:])
    values = []
    for s in (np.ones(3)-2*np.eye(3)):
        lo,hi = (np.log(q+sign*round_t*s)*s for sign in (-1,1))
        # At two dates i,j require min contrast i <= max contrast j + 2w.
        le = np.column_stack([lo[i]-hi[j],np.full(len(i),-2.)])
        eq = np.array([[*s,0.],[1.,1.,1.,0.]])
        value = minimum([0.,0.,0.,1.],le,np.zeros(len(i)),eq,np.array([0.,1.]))
        require(value is not None,'Factor LP')
        values.append(value)
    # A symmetric relative allowance +/- d widens each log interval by 2*atanh(d).
    return float(np.tanh(min(values)))


def pair_bound(lo,hi,i,j):
    """If own i/j=k is fixed, s_i - k s_j = (b_i - k b_j) * toll_share."""
    # Orient i,j so the parenthesis is positive and at most one.
    # The solution allows optimistic independent intervals even when share errors co-move.
    n = len(lo)
    o,z = np.ones(n),np.zeros(n)
    # Variables k, lower endpoint, spread. Every interval must intersect [l,l+w].
    le = np.vstack([np.column_stack([-hi[:,j],-o,-o]),
                    np.column_stack([lo[:,j],o,z])])
    b = np.r_[-lo[:,i],hi[:,i]]
    return minimum([0.,0.,1.],le,b)


def toll(q,round_t):
    require(q.ndim==2 and q.shape[1]==3 and np.min(q)>round_t>=0,'Shares')
    total = q.sum(1,keepdims=True)
    lo = (q-round_t)/(total+round_t)
    hi = (q+round_t)/(total-round_t)
    out = {}
    for k,r in enumerate(PLAN['routes']):
        i,j = [t for t in range(3) if t!=k]
        out[r] = min(pair_bound(lo,hi,i,j),pair_bound(lo,hi,j,i))
    return out


def inspect(q,years):
    groups = np.zeros(len(q),int)
    return dict(point=factor(q,groups),rounded=factor(q,groups,PLAN['rounding']),
                annual=factor(q,years,PLAN['rounding']),toll=toll(q,PLAN['rounding']))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['result'])==list(PLAN['samples']),'Samples')
    for k,values in v['result'].items():
        require(0<=values['annual']<=values['rounded']+1.e-8 and
                values['rounded']<=values['point']+1.e-8<1 and
                set(values['toll'])==set(PLAN['routes']) and min(values['toll'].values())>=0,
                'Nested relaxations')
        require(values['leave']['rounded']<=values['rounded']+1.e-8 and
                values['leave']['mica']<=values['toll']['mica']+1.e-8,'Leave one')
    return v


def run(base,out):
    private_directory(out)
    sr.validate(read(sr.OUT))
    tab = {row['month']:row for row in sr.cost.panel(base)}
    entries = []
    result = {}
    for key,dates in PLAN['samples'].items():
        seq = months(*dates)
        data = np.array([[float(tab[t][r+'_t']) for r in PLAN['routes']] for t in seq])
        years = np.array([int(t[:4]) for t in seq])
        z = inspect(data,years)
        rates = data/sr.rc.calendar_days(seq)[:,None]
        close(factor(rates,np.zeros(len(seq))),z['point'],1.e-8)
        leave = []
        for i,t in enumerate(seq):
            keep = np.arange(len(data))!=i
            w = inspect(data[keep],years[keep])
            leave.append(dict(sample=key,excluded=t,rounded=w['rounded'],annual=w['annual'],**w['toll']))
        entries.extend(leave)
        z['leave'] = {name:min(w[name] for w in leave) for name in ['rounded','annual',*PLAN['routes']]}
        result[key] = z
    return finish(out,validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),result=result)),
                  {'drop.csv':entries})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    v = run(a.base,a.out)
    if a.publish:
        write_json(OUT,v)
