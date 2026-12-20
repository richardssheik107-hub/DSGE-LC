"""Can a fixed stock offset or ownership classification explain price-stock correlation?

A deterministic upper bound for a continuous family of pooled correlations.
Never change the stored decisions, steady state or loadings.
"""
import argparse
from pathlib import Path
import numpy as np

from . import stock_comovement as co
from .record import (VERIFY,check_hashes,close,fingerprints,finish,measurement,months,
                     private_directory,read,require,write_json)

OUT = VERIFY/'lc_evidence_stock_offset_20261220.json'
FILES = [*co.FILES,co.OUT,Path(__file__).resolve()]
PLAN = dict(models=['O114','R116'],counts=[27,17,8],cells=128,grid=16,roundoff=1.e-10,
            q=['common_last','monthly'],s=['common_last','common_nearest','monthly'],
            note='Inventory = free + lambda times locked + b, lambda in [0,1], b>=0. '
                 'Pooled 32 fixed histories, centered within history. Omit one matched '
                 'growth pair at a time with no bridging across the omitted month.')


def envelope(p,inv,total,take):
    """x is a convex combination of the two normalized stock series.

    For any finite b>=0 there is an a in (0,1] with observed inventory
    proportional to 1+a*(x-1). The difference of its log divided by a equals
    dx times the reciprocal of an intermediate normalized level. Use triangle
    and Cauchy-Schwarz to control numerator and denominator separately.
    """
    require(p.shape==inv.shape==total.shape and inv.ndim==2 and p.shape[1]>=3
            and np.all(np.isfinite([p,inv,total])) and p.min()>0 and inv.min()>0
            and np.all(total>=inv),'Inputs')
    require(take.shape==(p.shape[1]-1,) and take.dtype==bool and sum(take)>=2,'Window')
    price = co.center(np.diff(np.log(p),axis=1)[:,take])
    norm = np.linalg.norm(price)
    require(norm>0,'Price')
    price /= norm
    I,F = [x/(.5*(x.max()+x.min())) for x in [inv,total]]
    u,v = [np.diff(x,axis=1)[:,take] for x in (I,F)]
    steps = np.linspace(0.,1.,PLAN['cells']+1)
    def affine(x,y):
        return (1.-steps)*x+steps*y
    def norms(x,y):
        # Norm is convex, so its maximum on a cell is at one endpoint.
        return np.sqrt(np.maximum(0.,(1.-steps)**2*np.sum(x*x)+steps**2*np.sum(y*y)
                       +2*steps*(1.-steps)*np.sum(x*y)))
    def both(z):
        return np.maximum(z[1:],z[:-1])
    eps = both(np.maximum(1./affine(I.min(),F.min())-1.,1.-1./affine(I.max(),F.max())))
    gap = eps*both(norms(u,v))
    upper_num = both(affine(np.sum(price*u),np.sum(price*v)))+gap
    upper_den = both(norms(co.center(u),co.center(v)))+gap
    if max(upper_num)>=-PLAN['roundoff'] or min(upper_den)<PLAN['roundoff']:
        return 1.
    return float(min(1.,max(upper_num/upper_den)+PLAN['roundoff']))


def fine(p,inv,total):
    """Pointwise envelope for all affine mixtures r and constant dilutions a.

    For normalized stock 1+a(x-1), divide the first log difference by a.
    The inverse log mean of levels lies between the inverse midpoint and
    trapezoidal mean of reciprocals. These are monotone in each endpoint.
    """
    count = PLAN['grid']
    I,F = [x/(.5*(x.max()+x.min())) for x in [inv,total]]
    r = np.linspace(0.,1.,count+1)[:,None,None]
    w = np.linspace(0.,1.,count+1)[:,None,None,None]
    X = I[None]+r*(F-I)[None]
    levels = 1.+w*(X[None]-1.)
    # A bilinear level has extrema at the corners of each rectangle.
    def corners(f):
        return f(f(levels[1:,1:],levels[:-1,1:]),f(levels[1:,:-1],levels[:-1,:-1]))
    lo,hi = corners(np.minimum),corners(np.maximum)
    min_factor = 2./(hi[...,1:]+hi[...,:-1])
    max_factor = .5*(1./lo[...,1:]+1./lo[...,:-1])
    dx = np.diff(X,axis=-1)
    ldx,hdx = np.minimum(dx[:-1],dx[1:]),np.maximum(dx[:-1],dx[1:])
    lower = np.minimum(ldx*min_factor,ldx*max_factor)
    upper = np.maximum(hdx*min_factor,hdx*max_factor)
    require(np.all(lower<=upper) and np.isfinite([lower,upper]).all(),'Family bounds')
    mid = .5*(lower+upper)
    err = .5*(upper-lower)
    dp = np.diff(np.log(p),axis=1)
    results = []
    for j in range(-1,dp.shape[1]):
        idx = np.arange(dp.shape[1])!=j
        x = co.center(dp[:,idx])
        x /= np.linalg.norm(x)
        m,h = mid[...,idx],err[...,idx]
        num = np.sum(m*x+h*abs(x),axis=(-2,-1))
        den = np.linalg.norm(m-m.mean(axis=-1,keepdims=True),axis=(-2,-1))
        den += np.linalg.norm(h,axis=(-2,-1))
        results.append(float(np.max(num/den)+PLAN['roundoff']) if
                       num.max()<-PLAN['roundoff'] and den.min()>PLAN['roundoff'] else 1.)
    return results


def empirical(dates,stock,rule,quotes,daily):
    price = np.array([np.mean([p for _,p in co.stock.market.scales.ray.w.la.pc.windows(daily,d,rule)])
                      /float(quotes[d]['cpi']) for d in dates])
    x,y = np.diff(np.log([price,stock]))
    def corr(j):
        use = np.arange(len(x))!=j
        return float(np.corrcoef(x[use],y[use])[0,1])
    return np.array([corr(j) for j in range(-1,len(x))])


def validate(v):
    check_hashes(v,FILES)
    parent = co.validate(read(co.OUT))
    require(v['plan']==PLAN and list(v['levels'])==[str(k) for k in PLAN['counts']],'Design')
    for length,info in v['levels'].items():
        n = int(length)
        require(list(info)==PLAN['models'],'Models')
        for name,record in info.items():
            wide = v['coarse'][length][name]
            require(len(wide)==n and all(x<=y for x,y in zip(record,wide,strict=True)),'Refinement')
            require(len(record)==n and np.isfinite(record).all() and -1<=min(record)<=max(record)<=1,
                    'Enclosures')
            for label,x in parent['results'].items():
                if co.PLAN['panels'][label]==n:
                    require(record[0]>=x['models'][name]['ps']-1.e-10,'Plant endpoint')
    require(list(v['checks'])==list(co.PLAN['panels']),'Market')
    for name,panel in v['checks'].items():
        n = co.PLAN['panels'][name]
        src = parent['results'][name]
        for j,(t,row) in enumerate(zip(panel,src['observed'],strict=True)):
            close(t['full'],row['ps'],1.e-10)
            close(t['range'][0],row['sensitivity']['ps'][0])
            close(t['range'][1],row['sensitivity']['ps'][1])
            for k in PLAN['models']:
                a = t['results'][k]
                seq = v['levels'][str(n)][k]
                close(a['margin'],row['ps']-seq[0])
                require(0<=a['positive']<n and (a['min_margin']>0)==(a['positive']==n-1)
                        and a['min_margin']>=t['range'][0]-max(seq[1:])-1.e-10,'Omissions')
    require(list(v['cross'])==PLAN['q'],'Volumes')
    for name,table in v['cross'].items():
        require(list(table)==PLAN['s'] and all(-1<=x<=1 for x in table.values()),'Sources')
        close(table[name],parent['results'][name]['observed'][0]['qs'])
    return v


def run(base,e,out):
    private_directory(out)
    parent = co.validate(read(co.OUT))
    paths = co.simulated(e)
    res = dict(sha256_lf=fingerprints(FILES),plan=PLAN,levels={},coarse={},checks={},cross={})
    for n in PLAN['counts']:
        tests = {}
        wide = {}
        for k in PLAN['models']:
            data = [paths[k][a][:,-n:] for a in ['spot','inv','physical']]
            wide[k] = [envelope(*data,np.arange(n-1)!=j) for j in range(-1,n-1)]
            tests[k] = list(map(min,wide[k],fine(*data)))
            print(n,k,tests[k][0],max(tests[k][1:]),flush=True)
        res['levels'][str(n)] = tests
        res['coarse'][str(n)] = wide
    quotes = {r['month']:r for r in co.stock.market.scales.ray.w.la.o.routes.setup.po.sp.sc.panel(base)}
    daily = measurement(base/'第一阶段_产业依据与方程检验/研究复核','daily_local.csv','计算结果')
    panels = {k:(d,q,s) for k,d,q,_,s in co.stock.surveys.panels(base,e/'库存口径/正式')}
    for origin,label in [('weekly_last','common_last'),('weekly_nearest','common_nearest')]:
        panels[label] = tuple(v[-17:] for v in panels[origin])
    detail = []
    for k,(dates,q,s) in panels.items():
        require(dates==months(parent['results'][k]['first'],co.PLAN['end']),'Actual calendar')
        all_rules = []
        for rule in co.PLAN['quotes']:
            y = empirical(dates,s,rule,quotes,daily)
            values = {}
            for name,u in res['levels'][str(len(s))].items():
                diff = y-u
                values[name] = dict(margin=float(diff[0]),min_margin=float(min(diff[1:])),
                                    positive=int(sum(diff[1:]>0)))
                detail.extend(dict(panel=k,rule=rule,model=name,omitted=dates[j] if j else 'full',
                                   observed=y[j],upper=u[j],gap=x) for j,x in enumerate(diff))
            all_rules.append(dict(full=float(y[0]),range=[float(min(y[1:])),float(max(y[1:]))],
                                  results=values))
        res['checks'][k] = all_rules
    for k in PLAN['q']:
        t,q,_ = panels[k]
        cross = {}
        for h in PLAN['s']:
            require(t==panels[h][0],'Panel overlap')
            cross[h] = float(np.corrcoef(np.diff(np.log([q,panels[h][2]])))[0,1])
        res['cross'][k] = cross
    return finish(out,validate(res),{'margins.csv':detail})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['base','e','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.e,args.out)
    if args.publish:
        write_json(OUT,result)
