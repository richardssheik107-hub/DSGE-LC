"""#509. Can each dated policy support *both* route quantities and active line space?

A convex mixture of histories is an outer bound. A witness of intersection is
not a stochastic transition, nor does it estimate a shock or observation law.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import (delivery_capacity_observations as data, delivery_capacity_branches as model,
               delivery_capacity_region as region, delivery_closure_verify as cv,
               delivery_news_score as news)
from .record import (ROOT, digest, finish, fingerprints, months, private_directory, read,
                     require)

DOC = ROOT/'references/lc_evidence_delivery_capacity_joint_20261226.json'
EPS = read(DOC)['epsilon']
DATES = [m for m in months('2024-08','2025-06') if m!='2025-04']
BANDS = ('shared_axis','rectangle')
COORD = ('q','c')
SOURCES = (489,495)
a,r = cv.a,cv.r
FILES = list(dict.fromkeys([*data.FILES,*model.FILES,*news.FILES,Path(region.__file__).resolve(),
                           DOC,Path(__file__).resolve()]))


def panel_bound(series,levels,axes=(0,1)):
    """Primal and Lagrange-dual bounds using the original box and simplex domains.

    Each month in the block appears only once among level variables. One simplex
    per target, not one per coordinate. A ticket for month t implies no claim
    about which branch is actually followed at t+1.
    """
    require(series and axes in ((0,),(1,),(0,1)),'At least one complete run of dates')
    dates = sorted(series)
    start = news.market.PRIOR[dates[0]]
    require([start,*dates]==months(start,dates[-1]),'No bridge across missing months')
    blocks = [np.asarray(series[d],dtype=float)[:,axes] for d in dates]
    n,h = len(dates),len(axes)
    dims = [len(z) for z in blocks]
    require(min(dims)>0 and all(np.isfinite(z).all() for z in blocks),'Nonempty dated support')
    require(all(m in levels for m in [start,*dates]),'Missing month in a measurement window')
    intervals = np.array([levels[d][COORD[j]] for d in [start,*dates] for j in axes])
    require(intervals.shape==((n+1)*h,2) and np.isfinite(intervals).all() and
            np.all(intervals[:,0]<=intervals[:,1]),'Finite measurement bounds')
    cut = len(intervals)
    size = cut+sum(dims)
    M = np.zeros((n*h,size))
    S = np.zeros((n,size))
    pos = cut
    simplex = []
    for t,z in enumerate(blocks):
        w = slice(pos,pos+len(z))
        simplex.append(w)
        pos += len(z)
        S[t,w] = 1.
        for j in range(h):
            i = t*h+j
            M[i,i],M[i,i+h] = -1.,1.
            M[i,w] = -z[:,j]
    A = np.vstack((M,-M))
    result = linprog(np.r_[np.zeros(size),1.],A_ub=np.column_stack([A,-np.ones(len(A))]),
                     b_ub=np.zeros(len(A)),A_eq=np.column_stack([S,np.zeros(n)]),b_eq=np.ones(n),
                     bounds=[*map(tuple,intervals),*[(0.,None)]*(sum(dims)+1)],
                     method='highs-ds',options={'dual_feasibility_tolerance':1.e-10,
                                                'primal_feasibility_tolerance':1.e-10})
    require(result.success and np.isfinite(result.fun),'No certified calendar solution')
    x = np.maximum(0.,result.x[:-1])
    x[:cut] = np.clip(result.x[:cut],*intervals.T)
    for w in simplex:
        require(x[w].sum()>0.,'Simplex normalization')
        x[w] /= x[w].sum()
    upper = float(max(abs(M@x)))
    # For any lambda>=0 with mass <=1 the slack coefficient is nonnegative.
    # Infimize remaining variables exactly over intervals and unit simplexes.
    lam = np.maximum(-result.ineqlin.marginals,0.)
    lam /= max(1.,float(sum(lam)))*(1.+1.e-12)
    require(lam.sum()<=1. and np.isfinite(lam).all(),'Feasible dual weights')
    coeff = A.T@lam
    inf = np.min(intervals*coeff[:cut,None],axis=1).sum()
    inf += sum(float(np.min(coeff[w])) for w in simplex)
    guard = 1.e-11*(1.+float(max(abs(coeff)))+float(np.abs(intervals).max())+float(np.abs(M).max()))
    lower = max(0.,float(inf)-guard)
    upper += guard
    require(0.<=lower<=upper and upper-lower<1.e-8 and
            abs(upper-result.fun)<=1.e-8,'Reconstructed bounds do not meet the original tolerance')
    label = 'separated' if lower>EPS else 'within_tolerance' if upper<=EPS else 'uncertain'
    return dict(status=label,lo=lower,hi=upper,dates=dates,coordinates=list(axes),
                levels=x[:cut].tolist(),weights=[x[w].tolist() for w in simplex],dual=lam.tolist())


def breaks(dates):
    runs = []
    for d in sorted(dates):
        if not runs or news.market.PRIOR[d]!=runs[-1][-1]:
            runs.append([])
        runs[-1].append(d)
    return runs


def identify(t,month,item,case,family,archive,src,indices,stamp):
    if family==489:
        initial = cv.sol.seed(t,src,month,item,indices)
        return (None,None,'missing_pair') if initial is None else (*initial[:2],'accepted')
    folder = cv.b.group(archive,t.ix,t.mode,cv.D)
    require(digest(folder/'index.json')==case['index'],'Verified #495 root')
    event, = [z for z in read(folder/'index.json')['events'] if z['month']==month]
    p = folder/month
    require(event['audit']==digest(p/'audit.json') and event['dates']==item['dates'],'Exact timing')
    initial = cv.sol.seed(t,src,month,item,indices)
    note,x,v = cv.sol.frozen(t,p,month,item,initial,stamp,False)
    require(note['cause']==event['cause'] and note['passed']==event['passed'],'Candidate status')
    if not event['passed']:
        return None,None,note['cause']
    return x,v,'accepted'


def dated(t,x,v,ledger,date,observation):
    """Read the positive collateral twins; require the same decisions as the scoring table."""
    require(x[0].shape==(8,27) and x[1].shape==(64,27) and date in DATES,'Standard layer only')
    branch = news.inspect(ledger,date,True)
    total = [model.levels(t,z,u)['q'].sum(axis=1) for z,u in zip(x[:2],v[:2],strict=True)]
    for k,original in [('p_q',np.repeat(total[0],8)),('c_q',total[1])]:
        cv.rr.close(original,[float(y[k]) for y in ledger],EPS)
    support = model.changes(t,x[0],v[0],x[1],v[1]).reshape(64,2)
    weights = news.probabilities(branch,observation,True)
    require(set(weights)=={'raw','prior','kernel'},'Only original weights')
    means = {}
    for k,z in weights.items():
        require(z.shape==(8,8) and min(z.ravel())>=0. and abs(z.sum()-1.)<1.e-12,'Unit probabilities')
        means[k] = z.ravel()@support
    cv.rr.close(means['raw'],support.mean(0),1.e-12)
    return support,means


def test_band(support,means,band):
    q,c = band['q'],band['c']
    expected = np.array([q[0]-c[1],q[1]-c[0]])
    cv.rr.close(expected,band['v_marginal'],1.e-12)
    check = region.analyze(support,q,c,tolerance=EPS)
    weighted = {k:region.analyze(u[None],q,c,tolerance=EPS)['branches']['status']
                for k,u in means.items() if k!='raw'}
    # The equal weight comparison in region.analyze uses exact binary observations.
    check['weighted'] = dict(raw=check['uniform']['status'],**weighted)
    check['centroids'] = {k:u.tolist() for k,u in means.items()}
    require(check['hull']['status']!='separated' or
            check['branches']['status']=='separated','Hull contains every individual branch')
    return check


def report_band(series,checks,levels):
    require(list(series)==list(checks),'Complete monthly records only')
    calendar = []
    for block in breaks(series):
        current = {d:series[d] for d in block}
        estimates = {k:panel_bound(current,levels,idx)
                     for k,idx in (('q',(0,)),('c',(1,)),('joint',(0,1)))}
        joint = estimates['joint']
        require(max(estimates[j]['lo'] for j in COORD)<=joint['hi'],'Shared slack dominates')
        require(max(checks[d]['hull']['gap'] for d in block)<=joint['hi']+1.e-10,
                'Shared level constraints cannot relax individual month bounds')
        calendar.append(estimates)
    counts = {}
    for d,z in checks.items():
        fields = {k:z[k]['status'] for k in ('branches','hull')}
        fields.update({k:u['status'] for k,u in z['projections'].items()})
        fields.update(z['weighted'])
        for name,status in fields.items():
            counts.setdefault(name,Counter())[status] += 1
    return dict(counts=counts,checks=checks,calendar=calendar)


def run(study,base,version,dest,family,archive=None):
    require(family in SOURCES and (archive is None)==(family==489),'Choose one signed source')
    require(version in ('A','B') and len(version)==1 and not dest.resolve().is_relative_to(ROOT),
            'Independent private inputs')
    registered = read(DOC)
    require(registered['id']==509 and EPS==1.e-8,'Fixed experiment and tolerance')
    receipts = [*FILES,*cv.FILES,a.OUT]
    cert = r.validate()
    if archive is not None:
        cert = cv.validate()
        receipts += [cv.c.OUT]
    before = fingerprints(receipts)
    observed = data.observations(study,version)
    levels = data.levels(study,version)
    prices = news.market.panel(study,version)
    require(sorted(observed)==DATES and len(DATES)==10 and
            all(set(record)==set(BANDS) for record in observed.values()),'Common window')
    cases = []
    for ix,mode in r.keys():
        t,info,src,indices,stamp = cv.sol.inputs(study,base,version,ix,mode)
        case = None
        if family==489:
            good,missing = r.observations(base,version,ix,mode,report=cert)
        else:
            good,missing = cv.observations(base,version,ix,mode)
            case, = [z for z in cert['cases'] if (z['ix'],z['mode'])==(ix,mode)]
        series,bad,ledger = {},{},{}
        checks = {k:{} for k in BANDS}
        for date in DATES:
            month, = [m for m,item in info.items() if date in item['dates']]
            x,v,cause = identify(t,month,info[month],case,family,archive,src,indices,stamp)
            require((date in good)==(x is not None) and (date in missing)==(x is None),
                    'Retain every missing observation date')
            if x is None:
                bad[date] = cause
                continue
            support,means = dated(t,x,v,good[date],date,prices[date])
            series[date] = support
            ledger[date] = dict(opening=month,branches=support.tolist())
            for k in BANDS:
                checks[k][date] = test_band(support,means,observed[date][k])
        stats = {k:report_band(series,checks[k],{d:u[k] for d,u in levels.items()}) for k in BANDS}
        require(len(bad)+len(series)==10,'No attrition')
        cases.append(dict(ix=ix,mode=mode,failed=bad,observed=len(series),bands=stats,model=ledger))
        print('checked',family,ix,mode,len(series),flush=True)
    require(before==fingerprints(receipts),'No upstream drift')
    return finish(private_directory(dest),dict(id=509,family=family,version=version,
                  sha256_lf=before,cases=cases),{})


def compare(dest,family):
    a1,b1 = [read(dest/k/'audit.json') for k in ('A','B')]
    require(a1.pop('version')=='A' and b1.pop('version')=='B' and a1==b1 and
            a1['family']==family and a1['id']==509,'Rebuilds disagree')
    cv.check_hashes(a1,[*FILES,*cv.FILES,a.OUT]+([cv.c.OUT] if family==495 else []))
    require([(z['ix'],z['mode']) for z in a1['cases']]==list(r.keys()),'All policies')
    for z in a1['cases']:
        require(len(z['failed'])+z['observed']==10 and len(z['model'])==z['observed'],
                'Complete date counts')
        for k,u in z['bands'].items():
            print(z['ix'],z['mode'],k,{m:t.get('separated',0) for m,t in u['counts'].items()},
                  [[p[j]['status'] for j in ('q','c','joint')] for p in u['calendar']])
    return a1


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('study','base','archive','dest'):
        cli.add_argument('--'+key,type=Path,required=(key=='dest'))
    cli.add_argument('--family',type=int,choices=SOURCES,required=True)
    cli.add_argument('--version',choices=('A','B'))
    args = cli.parse_args()
    if args.version:
        require(args.study and args.base,'Licensed experiment requires local archives')
        args.dest = args.dest/args.version
        run(**vars(args))
    else:
        compare(args.dest,args.family)
