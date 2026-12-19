"""Project the same price, output and production-route accounts on calendar dummies."""
import argparse
from pathlib import Path

import numpy as np

from . import calendar_split as cal, pq_routes as pq
from .record import (HERE, VERIFY, check_hashes, close, finish, fingerprints, months,
                     private_directory, read, require, write_json)


SPEC = HERE/'calendar_routes_scope.json'
PLAN = read(SPEC)
FILES = list(dict.fromkeys([SPEC,Path(__file__).resolve(),*cal.FILES,cal.OUT,*pq.FILES,pq.OUT]))
OUT = VERIFY/'lc_evidence_calendar_routes_20261220.json'
ROUTES = pq.ROUTES
ACTIVE = ROUTES[:3]
DESIGNS = tuple(PLAN['designs'])
CASES = [(mode,design,omit) for mode in PLAN['modes'] for design in DESIGNS for omit in range(13)]


def design(dates,kind):
    require(kind in DESIGNS,'Unknown calendar control')
    groups = [np.ones((len(dates),1))]
    if kind!='intercept':
        groups.append(np.eye(12)[[int(t[-2:])-1 for t in dates]])
    if kind=='month_year':
        groups.append(np.eye(3)[[int(t[:4])-2023 for t in dates]])
    return np.column_stack(groups)


def parts(t,tons,rates):
    require(t.shape==(33,) and list(tons)==list(ROUTES) and list(rates)==list(ACTIVE)
            and all(v.shape==t.shape and np.min(v)>0 for v in tons.values())
            and all(v.shape==t.shape and v.min()>.005 and v.max()<=.995 for v in rates.values()),
            'Route domain')
    weights = {}
    den = pq.meanlog(t)
    z = {name:np.diff(v)/den for name,v in tons.items()}
    z['unallocated'] = np.diff(t-sum(tons.values()))/den
    z['all'] = np.diff(np.log(t))
    require(np.max(abs(z['all']-sum(z[k] for k in (*ROUTES,'unallocated'))))<1e-13,'Route accounting')
    for name,u in rates.items():
        weights[name] = pq.meanlog(tons[name])/den
        carry = weights[name]*np.diff(np.log(u))
        other = weights[name]*np.diff(np.log(tons[name]/u))
        require(np.max(abs(carry+other-z[name]))<1e-13,'Utilization identity')
        z[name+'_use'],z[name+'_base'] = carry,other
    z['sum_use'] = sum(z[k+'_use'] for k in ACTIVE)
    z['sum_base'] = sum(z[k+'_base'] for k in ACTIVE)
    return z,weights


def account(p,dates,rates,entries,weights,kind,omit):
    keep = np.array([int(d[-2:])!=omit for d in dates])
    d = design(dates,kind)[keep]
    u,s,_ = np.linalg.svd(d,full_matrices=False)
    rank = int(np.sum(s>s[0]*1e-12))
    rem = np.eye(len(d))-u[:,:rank]@u[:,:rank].T
    src = np.column_stack([p,*entries.values()])[keep]
    res = rem@src
    require(np.allclose(res,src-d@np.linalg.lstsq(d,src,rcond=1e-12)[0],atol=1e-12,rtol=1e-12),
            'Projection and regression')
    a = res[:,0]
    b = rem@entries['all'][keep]
    normal = np.linalg.norm(a)*np.linalg.norm(b)
    require(normal>0 and len(a)>rank,'No residual variation')
    coeff = np.zeros(len(p))
    coeff[keep] = a/normal
    detail = {key:float(coeff@v) for key,v in entries.items()}
    for j,k in enumerate(entries):
        close(detail[k],float(a@res[:,j+1]/normal),1e-12)
    bounds = {k:pq.rounded(coeff*weights[k],rates[k]) for k in ACTIVE}
    return dict(n=len(a),rank=rank,df=len(a)-rank,**detail,low=sum(z[0] for z in bounds.values()),
                high=sum(z[1] for z in bounds.values()))


def validate(v):
    check_hashes(v,FILES)
    ref = cal.validate(read(cal.OUT))
    prev = pq.validate(read(pq.OUT))
    require([(r['mode'],r['design'],r['omit']) for r in v['rows']]==CASES,'All designs')
    dates = months(*PLAN['levels'])[1:]
    for r in v['rows']:
        w = r['omit']
        n = sum(int(t[-2:])!=w for t in dates)
        rank = dict(intercept=1,month=12-bool(w),month_year=14-bool(w))[r['design']]
        require(n==r['n'] and rank==r['rank'] and n-rank==r['df'] and -1<=r['all']<=1
                and r['low']<=r['sum_use']<=r['high'],'Calendar ranges')
        for k in ACTIVE:
            close(r[k],r[k+'_use']+r[k+'_base'],1e-11)
        for k in ('use','base'):
            close(r['sum_'+k],sum(r[c+'_'+k] for c in ACTIVE),1e-11)
        close(r['all'],r['sum_use']+r['sum_base']+r['recycle']+r['unallocated'],1e-11)
        if not w and r['design']!='month_year':
            x = next(m for m in ref[r['mode']]['rows'] if m['cut']==36 and m['window']=='late')
            close(r['all'],x['raw' if r['design']=='intercept' else 'residual'],1e-11)
        if not w and r['design']=='intercept':
            key = 'book_main' if r['mode']=='monthly' else 'daily_main'
            for z in prev['summary']:
                if z['case']==key:
                    close(r[z['part']],z['contribution'],1e-11)
                    if z['part']=='sum_use':
                        for bound in ('low','high'):
                            close(r[bound],z[bound],1e-11)
    return v


def run(base,out):
    sig = fingerprints(FILES)
    data = pq.setup.po.sp.sc.panel(base)[2:]
    dates = [v['month'] for v in data]
    require(dates==months(*PLAN['levels'])==cal.DATES[36:] and len(dates)==PLAN['months']
            and list(ROUTES)==PLAN['columns'],'Coverage')
    def vec(k):
        x = np.array([float(v[k]) for v in data])
        require(np.isfinite(x).all() and x.min()>0,'Input '+k)
        return x
    p = np.diff(np.log(vec('monthly_spot')/vec('cpi')))
    rates = {k:vec(k+'_pct')/100 for k in ACTIVE}
    rows = []
    for mode in PLAN['modes']:
        div = cal.market.prior.DAYS[36:] if mode=='daily' else 1.
        t = vec('book_t')/div
        tons = {k:vec(k+'_t')/div for k in ROUTES}
        z,weights = parts(t,tons,rates)
        for kind in DESIGNS:
            for omit in range(13):
                v = account(p,dates[1:],rates,z,weights,kind,omit)
                rows.append(dict(mode=mode,design=kind,omit=omit,**v))
    rec = validate(dict(sha256_lf=sig,rows=rows))
    return finish(private_directory(out),rec,{'cases.csv':rows})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(bool(a.base)==bool(a.out) and (a.base or not a.publish),'Complete local inputs')
    rec = run(a.base,a.out) if a.base else validate(read(OUT))
    if a.publish:
        write_json(OUT,rec)
    print(len(rec['rows']))
