"""Bridge 259 and 253 using the same target months, inventory and growth convention."""
import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np

from . import execution as ex, recent_four as rf
from .record import (ROOT,VERIFY,check_hashes,fingerprints,finish,mapped,months,private_directory,
                     read,require,rows,write_json)

DOC = ROOT/'references/lc_evidence_output_scope_20261225.json'
OUT = VERIFY/'lc_evidence_output_scope_20261225.json'
costs = rf.rm.ls.early.bridge.tp.tc.costs
FILES = list(dict.fromkeys([*ex.FILES,ex.OUT,*rf.FILES,rf.OUT,Path(costs.__file__).resolve(),
                            costs.em.OUT,DOC,Path(__file__).resolve()]))
PLAN = read(DOC)
NAMES = ['domestic','primary','four',*PLAN['routes'],'gap']


def load(base,night):
    panel = ex.load(base,night)
    old = mapped(ex.pe.pv.co.archived(base/'生产决策_20261220/Mysteel'),'month')
    extend = mapped(rows(night/'排产延续A/核验/monthly.csv',
                    read(ex.fe.OUT)['local_sha256']['monthly.csv']),'month')
    domestic = {**old,**extend}
    start,end = rf.rm.ls.inputs(base/'续期联合_20261223/市场核验B',night/'后期核验A')
    add = rows(night/'产量延续A/核验/levels.csv',read(rf.prod.OUT)['local_sha256']['levels.csv'])
    early = mapped(costs.panel(base),'month')
    require(end[-1]['month']==add[0]['month']=='2026-02' and
            all(float(end[-1][k])==float(add[0][k]) for k in PLAN['routes']),'Overlap')
    levels = start+end+add[1:]
    dates = [z['month'] for z in levels]
    require(dates==months('2024-05','2026-06') and dates[2:]==[d['month'] for d in panel],
            'Same 24 targets')
    routes = []
    for j,z in enumerate(levels):
        t = z['month']
        a = [float(early[t][k+'_t'] if j<len(start) else z[k]) for k in PLAN['routes']]
        require(min(a)>0 and sum(a[:3])==float(z['q']),'Three primary routes')
        routes.append(a)
    actual = np.array([float(domestic[t]['actual_t']) for t in dates[1:]])
    np.testing.assert_allclose(actual[1:]/actual[:-1]-1.,[d['y'] for d in panel],atol=1.e-12,rtol=0.)
    # Check the underlying inventory series across both archives, including the February join.
    prior,tail = rf.inputs(base,night)
    main = rf.PLAN['primary']
    path = np.r_[prior[main][:,2],tail[main][:,2]]
    x = np.array([d['x'] for d in panel])
    np.testing.assert_allclose(np.expm1(path[:-1]),x,atol=1.e-12,rtol=0.)
    days = np.array([monthrange(*map(int,t.split('-')))[1] for t in dates[1:]])
    return dates[2:],x,actual,np.array(routes[1:]),days


def components(total,routes):
    require(total.ndim==1 and routes.shape==(len(total),4) and min(total.min(),routes.min())>0,
            'Complete positive outputs')
    q = routes[:,:3].sum(1)
    all_four = routes.sum(1)
    levels = np.stack([total,q,all_four],1)
    own = np.diff(levels,axis=0)/levels[:-1]
    shares = np.diff(np.column_stack([routes,total-all_four]),axis=0)/total[:-1,None]
    np.testing.assert_allclose(own[:,0],shares.sum(1),atol=1.e-13,rtol=0.)
    return np.column_stack([own,shares])


def scores(x,y):
    u,v = x-x.mean(),y-y.mean(0)
    d = np.linalg.norm(u)*np.linalg.norm(v,axis=0)
    require(d[:3].min()>1.e-14,'Nonconstant growth')
    d[3:] = d[0]
    a = u@v/d
    require(np.isfinite(a).all() and abs(a[0]-sum(a[3:]))<1.e-11,'Contributions')
    return a


def summarize(x,y):
    # Target t depends on output t,t-1 and stocks t-1,t-2.
    n = len(x)
    omissions = []
    for j in range(n+2):
        use = (np.arange(n)>j)|(np.arange(n)+2<j)
        omissions.append(scores(x[use],y[use]))
    return dict(n=n,full=scores(x,y).tolist(),low=np.min(omissions,0).tolist(),
                high=np.max(omissions,0).tolist(),omissions=len(omissions))


def validate(v):
    check_hashes(v,FILES)
    base = ex.validate(read(ex.OUT))
    rf.validate(read(rf.OUT))
    require(v['plan']==PLAN and v['names']==NAMES and len(v['cases'])==4,'Scope')
    for j,c in enumerate(v['cases']):
        tag,lo,hi = PLAN['windows'][j%2]
        ref = base['panels'][tag]['raw']
        require((c['window'],c['measure'])==(tag,PLAN['measures'][j//2]) and
                c['n']==ref['n']==len(months(lo,hi))==c['omissions']-2,'Matched dates')
        if j<2:
            require(abs(c['full'][0]-ref['total'])<1.e-11,'259 match')
        require(abs(c['full'][0]-sum(c['full'][3:]))<1.e-11 and
                all(len(c[k])==len(NAMES) and np.isfinite(c[k]).all() for k in ['low','high','full'])
                and np.all(np.less_equal(c['low'],c['high'])),'Numerical checks')
    return v


def run(base,night,out):
    private_directory(out)
    dates,x,actual,routes,days = load(base,night)
    cases,table = [],[]
    for mode,scale in zip(PLAN['measures'],[np.ones_like(days),days],strict=True):
        y = components(actual/scale,routes/scale[:,None])
        for tag,lo,hi in PLAN['windows']:
            idx = [dates.index(t) for t in months(lo,hi)]
            c = summarize(x[idx],y[idx])
            cases.append(dict(window=tag,measure=mode,**c))
            print(tag,mode,c['full'],flush=True)
            for j in idx:
                table.append(dict(month=dates[j],mode=mode,prior_stock=x[j],
                                  **dict(zip(NAMES,y[j],strict=True))))
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=cases,names=NAMES))
    return finish(out,v,{'paired.csv':table})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','night','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.base,a.night,a.out)
    if a.publish:
        write_json(OUT,v)
