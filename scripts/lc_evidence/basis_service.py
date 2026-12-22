"""Use the same producer's pricing and stock Euler conditions to test observed carry."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import operating_carry as oc, conditional_channels as ch, settle_test as st
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_basis_service_20261222.json'
FILES = list(dict.fromkeys([*oc.FILES,*ch.FILES,*st.FILES,oc.OUT,st.REF,Path(__file__).resolve()]))
PLAN = dict(names=['O114','R116'],n=896,signs=16,price=['close','settle'],clock=['10th','30d'],
            windows=['all','2024','2025'],unit='F/P minus one, fraction of spot',
            note='One calendar quote per delivery. No overlap between adjacent contracts required. '
            'Compare with the union hull of both policies. Allow a common intercept and a term '
            'linear in days. Also allow any effect specific to exact days remaining. '
            'Check all single omissions. Diagnostic ex post, no forward equivalence assumed.')


def model(e,name,record):
    folder = e/f'七阶库存边际{name}'
    require(digest(folder/'audit.json')==record['archive'],'Carry archive')
    source = read(folder/'audit.json')
    files = source['local_sha256']
    stock = rows(folder/'carry.csv',files['carry.csv'])
    kids = rows(folder/'children.csv',files['children.csv'])
    prior = ch.read_archive(e/ch.ARCHIVE[oc.PLAN['models'].index(name)],record['source'])
    p = record['params']
    a,d = p['survival'],p['share']
    require(len(stock)==896 and len(kids)==896*16,'Panel')
    out = []
    for j,r in enumerate(stock):
        i,t = int(r['path']),int(r['t'])
        require((i,t)==(j//28,34+j%28) and r['accepted']=='True','Missing date')
        z = prior[i,t]
        P,F,I = z['spot'],z['forward'],z['inv']
        close(P,float(r['spot']),1e-12)
        close(I,float(r['inventory']),1e-12)
        nxt = kids[j*16:j*16+16]
        require(all((int(c['path']),int(c['t']),int(c['sign']))==(i,t,k)
                    for k,c in enumerate(nxt)),'Successor identity')
        M,S,U = np.array([[float(c[k]) for c in nxt] for k in ['M','next_spot','next_U']])
        b = float(M.mean())
        close(b,float(r['mean_m']),1e-12)
        require(min(M)>0 and min(P,F,I)>0,'Interior')
        payoff = float(M@(S-F)/16)
        price = float((M@S)/(16*b))
        service = float(d*float(r['U'])+a*(1-d)*(M@U/16))
        cost = p['linear']+p['quadratic']*I
        close(service,float(r['service_value']),1e-11)
        gap = float(P+cost-a*b*F-service)
        basis = F/P-1
        implied = (1+cost/P-service/P)/(a*b)-1
        require(max(abs(gap),abs(price-F),abs(implied-basis),abs(payoff))<1e-8,'E22 or E24')
        out.append(dict(name=name,path=i,t=t,basis=basis,service=service/P,cost=cost/P,
                        ab=a*b,gap=gap,payoff=payoff,price_error=abs(price-F),
                        basis_error=abs(implied-basis)))
    return out


def constant_gap(x,lo,hi):
    # Distance in L-infinity to one common shift plus unrestricted elements of [lo,hi].
    return float(max(0.,(np.ptp(x)-(hi-lo))/2))


def maximum_count(x,width):
    return max(int(np.sum((v<=x)&(x<=v+width+1e-14))) for v in x)


def term_gap(x,days,lo,hi):
    # For a fixed slope solve intercept analytically. Min spread is attained at
    # a pairwise line crossing, unless dates are constant.
    day = np.asarray(days,dtype=float)-30.
    spread = day[:,None]-day
    diff = x[:,None]-x
    slopes = np.r_[0.,diff[spread>0]/spread[spread>0]]
    best = min(constant_gap(x-m*day,lo,hi) for m in slopes)
    A = np.column_stack([np.ones(len(x)),day])
    lp = linprog([0,0,1],A_ub=np.column_stack([np.vstack([A,-A]),-np.ones(2*len(x))]),
                 b_ub=np.r_[x-lo,hi-x],bounds=[(None,None),(None,None),(0,None)],method='highs')
    require(lp.success,'Quote mapping LP')
    close(best,lp.fun,1e-9)
    return best


def evaluate(market,left,right):
    x = np.array([r['basis'] for r in market])
    days = np.array([r['days'] for r in market])
    clusters = [x[days==k] for k in np.unique(days)]
    keep = [np.arange(len(x))!=i for i in range(len(x))]
    r = dict(n=len(x),low=float(min(x)),median=float(np.median(x)),high=float(max(x)),
             exact=int(np.sum((left<=x)&(x<=right))),fixed=maximum_count(x,right-left),
             flat=constant_gap(x,left,right),linear=term_gap(x,days,left,right),
             by_day=max(constant_gap(v,left,right) for v in clusters),
             repeated=sum(len(v) for v in clusters if len(v)>1),
             omit_linear=min(term_gap(x[k],days[k],left,right) for k in keep),
             omit_day=min(max(constant_gap(x[k][days[k]==v],left,right)
                              for v in np.unique(days[k])) for k in keep))
    return r


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['inputs']==read(st.REF)['inputs'],'Settings')
    require(list(v['models'])==PLAN['names'] and len(v['market'])==12,'Scope')
    lo,hi = v['hull']
    for model in v['models'].values():
        require(model['n']==896 and model['peak']<1.e-8 and
                lo<=model['basis'][0]<model['basis'][1]<=hi,'No-arbitrage identity')
    for key,r in v['market'].items():
        clock,price,window = key.split('_')
        n = {'all':21,'2024':12,'2025':9}[window]-int(clock=='30d' and window!='2025')
        require(r['n']==n and 0<=r['exact']<=r['fixed']<=n and 0<=r['repeated']<=n,'Systems')
        close(r['flat'],max(0.,(r['high']-r['low']-hi+lo)/2))
        require(0<=r['omit_day']<=r['by_day']+1.e-10<=r['linear']+2.e-10<=r['flat']+3.e-10
                and r['omit_day']<=r['omit_linear']+1.e-10<=r['linear']+2.e-10,'Nesting')
    return v


def run(base,e,book,out):
    private_directory(out)
    data,inputs = st.load(base/'第一阶段_产业依据与方程检验/研究复核',book)
    archive = oc.validate(read(oc.OUT))['cases']
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,inputs=inputs,models={},market={})
    history,quotes = [],[]
    for name in PLAN['names']:
        sample = model(e,name,archive[name])
        z = {k:[min(t[k] for t in sample),max(t[k] for t in sample)]
             for k in ['basis','service','ab','cost']}
        peak = max(abs(t[k]) for t in sample for k in ['gap','payoff','price_error','basis_error'])
        v['models'][name] = dict(n=len(sample),peak=peak,**z)
        history.extend(sample)
    left,right = min(x['basis'] for x in history),max(x['basis'] for x in history)
    v['hull'] = [left,right]
    abmax = max(t['ab'] for t in history)
    abmin = min(t['ab'] for t in history)
    cmin = min(t['cost'] for t in history)
    cmax = max(t['cost'] for t in history)
    smin = min(t['service'] for t in history)
    smax = max(t['service'] for t in history)
    # Independent extremes relax all cross-state restrictions except positivity.
    v['relaxed'] = [(1+cmin-smax)/abmax-1,(1+cmax-smin)/abmin-1]
    for clock in PLAN['clock']:
        for price in PLAN['price']:
            sample = []
            for t in data:
                if t['quote']!=clock:
                    continue
                b = t[price]/t['spot']-1
                sample.append(dict(clock=clock,price=price,month=t['month'],days=t['days'],basis=b,
                                   need_low=1+cmin-abmax*(1+b),need_high=1+cmax-abmin*(1+b)))
            quotes.extend(sample)
            for window in PLAN['windows']:
                subset = [r for r in sample if window=='all' or r['month'].startswith(window)]
                z = evaluate(subset,left,right)
                z['short'] = sum(r['need_high']<smin for r in subset)
                z['excess'] = sum(r['need_low']>smax for r in subset)
                z['negative'] = sum(r['need_high']<0 for r in subset)
                z['relaxed_linear'] = evaluate(subset,*v['relaxed'])['linear']
                v['market'][f'{clock}_{price}_{window}'] = z
    return finish(out,validate(v),{'model.csv':history,'quoted.csv':quotes})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['base','e','book','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    audit = run(args.base,args.e,args.book,args.out)
    if args.publish:
        write_json(OUT,audit)
