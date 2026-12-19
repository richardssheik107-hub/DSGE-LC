"""Necessary conditions on level ratios from physical depreciation, E09 and E24."""
import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np

from model.dsge.parameters import Parameters
from . import pre_capacity as cap, lead_test_measure as data
from .record import (HERE, VERIFY, check_hashes, close, fingerprints, finish, months,
                     private_directory, read, require, write_json)

PLAN_FILE = HERE/'price_bounds_scope.json'
PLAN = read(PLAN_FILE)
OUT = VERIFY/'lc_evidence_price_bounds_20261220.json'
FILES = list(dict.fromkeys([*cap.FILES,*data.FILES,PLAN_FILE,Path(__file__).resolve()]))
r = cap.r


def constants(case):
    """Rational bounds. Power 20 removes the fractional CES and input exponents."""
    p = Parameters().validate()
    cap.ec.certify()
    require((p.alpha_q,p.nu_q,p.adjustment_q,p.storage_linear,p.storage_quadratic,p.depreciation,
             p.construction_lag,p.ramp_weights)==(.8,2.,.15,.02,.05,.03,3,(.45,.80)),'Equation values')
    A,U,I,B,b = [r(case[k]) for k in ('A','U','I','B','b')]
    require(0<=b<=B and B>0 and 0<=I<=A and A>0 and U>0 and (b==0 or I==0),'Range')
    x,v = (r(.62),r(.90)) if A<=1 else (r(.70),r(.82))
    require(v*(A/5+v)<1,'v lower bound')
    # theta*v >= x/(1+x)*v if x reached the cutoff. d^.15*C^.10
    # is maximized at d=.6*A, C=.4*A under d+C<=A.
    lhs = x**40*(x*v/(1+x))**8
    rhs = ((r(1.8)*r(.362)**2/r(.61))**20*r(.60)**12 *
           (r(.60)*A)**3*(r(.40)*A)**2)
    require(lhs>rhs,'CES x bound')
    require(r(.2)/(1-r(.04))<r(.21),'Nonwage upper bound')
    low = r(.61)/5+r(.19)
    high = r(.658)*(1+x)**2/5+r(.21)+r(.80)
    a = r(.15)
    surv = r(.99)
    base = low-a*B*U
    # b>0 is used only if tomorrow's output must be positive (zero ending stock).
    bonus = (b if base>=0 else B)*base
    den = 1+B+1/surv
    intercept = ((1+B)*low+bonus-(r(.02)+r(.05)*I)/surv)/den
    return dict(x=float(x),v=float(v),upper=float(high),lower=float(intercept),
                gain=float((1+B)*a/den),adjust=float(a),B=float(B),cap=float(min(A,U)),
                gap=float(lhs-rhs))


def distinct_pairs(edges):
    """Maximum matching, with a disjoint-date check and a same-size vertex cover."""
    graph = {}
    for h,l in edges:
        graph.setdefault(h,set()).add(l)
    require(not set(graph).intersection(l for h,l in edges),'Overlapping high/low date sets')
    partner = {}
    def visit(h,visited):
        for l in sorted(graph[h]-visited):
            if l in visited:
                continue
            visited.add(l)
            if l not in partner or visit(partner[l],visited):
                partner[l] = h
                return True
        return False
    for h in sorted(graph):
        visit(h,set())
    high = set(graph)-set(partner.values())
    while True:
        low = {l for h in high for l in graph[h]}
        new = high|{partner[l] for l in low}
        if new==high:
            break
        high = new
    cover = (set(graph)-high)|low
    require(len(cover)==len(partner) and all(h in cover or l in cover for h,l in edges),'Matching')
    return {h:l for l,h in partner.items()}


def score(p,q,c,err):
    """Compute an outer bound on P_h/P_l over all common unit scales."""
    mask = PLAN['guard']
    require(len(p)==len(q) and len(p)>4 and min(q)>0 and min(p)>0,'Input')
    # q is normalized by its window maximum. The multiplier is now in [0,cap*exp(err)].
    q = q/np.max(q)
    f = np.exp(err)
    top = c['cap']*f
    highs = np.flatnonzero(q[1:]*f*f/q[:-1] < .97-mask)+1
    lows = np.arange(1,len(q)-2)
    upper = c['adjust']*((1+c['B'])*q[highs]*f-q[highs-1]/f)
    lower = c['gain']*(q[lows]/f-q[lows-1]*f)
    all_rows = []
    bad = []
    skipped = 0
    first = c['upper']/c['lower'] if c['lower']>0 else np.inf
    for i,h in enumerate(highs):
        for j,l in enumerate(lows):
            if h==l:
                continue
            U = c['upper']+top*upper[i]
            L = c['lower']+top*lower[j]
            if min(L,c['lower'])<=0.:
                skipped += 1
                continue
            require(U>0,'Price upper bound')
            ratio = max(first,U/L)
            observed = p[h]/p[l]
            gap = np.log(observed/ratio)
            # Independently intersect both restrictions on the price multiplier
            # at both ends of the quantity-scale interval. Differences are linear.
            excess = min(c['lower']/p[l]-c['upper']/p[h],L/p[l]-U/p[h])
            if abs(gap)>mask:
                require((excess>0)==(gap>0),'Scale intersection')
            if gap>mask:
                bad.append((int(h),int(l)))
            all_rows.append(dict(h=int(h),l=int(l),observed=float(observed),limit=float(ratio),
                                 log_gap=float(gap),floor=max(0.,float(gap)/2.)))
    matches = distinct_pairs(bad)
    for row in all_rows:
        row['paired'] = matches.get(row['h'])==row['l']
    peak = max(all_rows,key=lambda z:z['log_gap'],default={})
    return dict(slack=len(highs),tested=len(all_rows),skipped=skipped,violations=len(bad),
                high_dates=len(set(h for h,l in bad)),low_dates=len(set(l for h,l in bad)),
                pairs=len(matches),floor=peak.get('floor',0.),
                ratio=peak.get('observed'),limit=peak.get('limit')),all_rows


def validate(rec):
    check_hashes(rec,FILES)
    vals = [constants(z) for z in PLAN['cases']]
    require(rec['constants']==vals,'Constants')
    expected = [(name,unit,i,delta) for name in PLAN['windows'] for unit in ('month','day')
                for i in range(len(vals)) for delta in PLAN['errors']]
    seen = {}
    for a,key in zip(rec['results'],expected,strict=True):
        name,unit,i,delta = key
        require((a['window'],a['unit'],a['scenario'],a['delta'])==key,'Keys')
        lo,hi = PLAN['windows'][name]
        require(0<=a['slack']<hi-lo and
                0<=a['pairs']<=min(a['high_dates'],a['low_dates'])<=a['violations']<=a['tested']
                and a['high_dates']<=a['slack'] and (a['violations']==0)==(a['pairs']==0),'Totals')
        if a['tested']:
            close(max(0.,np.log(a['ratio']/a['limit'])/2.),a['floor'],1.e-12)
        else:
            require(a['ratio'] is None and a['limit'] is None and a['floor']==0.,'No pair')
        prev = seen.get(key[:3])
        if prev is not None:
            require(all(a[k]<=prev[k]+1e-12 for k in ('floor','slack','pairs','violations')),'Nested errors')
        seen[key[:3]] = a
    return rec


def run(base,out):
    sig = fingerprints(FILES)
    _,levels = data.empirical(base)
    p,q = np.exp(levels).T
    calendar = months('2020-01','2025-09')
    days = np.array([monthrange(*map(int,z.split('-')))[1] for z in calendar])
    coefs = [constants(z) for z in PLAN['cases']]
    result,private = [],[]
    for name,(lo,hi) in PLAN['windows'].items():
        for unit,level in [('month',q),('day',q/days)]:
            for idx,c in enumerate(coefs):
                for err in PLAN['errors']:
                    keys = dict(window=name,unit=unit,scenario=idx,delta=err)
                    a,b = score(p[lo:hi],level[lo:hi],c,err)
                    result.append(dict(**keys,**a))
                    for row in b:
                        private.append(dict(**keys,high_date=calendar[lo+row['h']],
                                            low_date=calendar[lo+row['l']],**row))
    rec = validate(dict(sha256_lf=sig,constants=coefs,results=result))
    return finish(private_directory(out),rec,{'windows.csv':result,'pairs.csv':private})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.base or args.out:
        require(args.base and args.out,'Full input')
        result = run(args.base,args.out)
        if args.publish:
            write_json(OUT,result)
    else:
        require(not args.publish,'Full run needed')
        result = validate(read(OUT))
    for z in result['results']:
        if z['unit']=='month' and not z['delta']:
            print(z['window'],z['scenario'],z['pairs'],z['floor'])
