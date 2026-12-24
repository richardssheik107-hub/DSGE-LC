"""Matched-month arithmetic decomposition of primary output by route and reported utilization."""
import argparse
from pathlib import Path
import numpy as np

from . import stock_scale as ss, supply_frontier as sf
from .record import (VERIFY,check_hashes,fingerprints,finish,mapped,months,private_directory,
                     read,require,rows,write_json)

os = ss.sb.oscope
OUT = VERIFY/'lc_evidence_route_scale_20261225.json'
FILES = list(dict.fromkeys([*ss.FILES,ss.OUT,*sf.FILES,sf.OUT,Path(__file__).resolve()]))
PLAN = dict(early=months('2024-08','2025-05'),late=months('2025-08','2026-05'),
            routes=['sc','mica','salt'],rate_half_pp=.5,
            method='Symmetric midpoint split of changes in Q = u * (Q/u). Normalize by sum of '
                   'all early primary output. Vary reported rates only; preserve output exactly. '
                   'The inferred denominator is not a capacity measurement. After section 284.')
NAMES = ['change','rate','denominator','rate_low','rate_high','den_low','den_high']


def inputs(base,night):
    t,_,_,r,_ = os.load(base,night)
    calendar = [os.ex.pe.lag(k) for k in t]
    require(calendar[2:12]==PLAN['early'] and calendar[14:]==PLAN['late'],'Matched year')
    z = mapped(os.costs.panel(base),'month')
    check_hashes(read(sf.OUT),sf.FILES)
    c = mapped(sf.survey(base)[2],'month')
    end = mapped(rows(night/'产量延续A/核验/rates.csv',
                 read(os.rf.prod.OUT)['local_sha256']['rates.csv']),'month')
    order = PLAN['routes']
    rates = {}
    for m in calendar:
        choices = []
        if m in z:
            choices.append([float(z[m][k+'_pct']) for k in order])
        for a in [c,end]:
            if m in a:
                choices.append([float(a[m][k+'_rate']) for k in order])
        require(choices and all(x==choices[0] for x in choices),'Rate continuity')
        rates[m] = choices[0]
    require(set(z)&set(c)==set(months('2025-06','2025-09')) and
            set(c)&set(end)=={'2026-02'},'Overlap dates')
    u = np.array([rates[m] for m in calendar])/100.
    q = r[:-1,:3]
    require(q.shape==u.shape==(24,3),'Matched levels')
    return q[2:12],q[14:],u[2:12],u[14:]


def terms(a,b,u,v):
    e = PLAN['rate_half_pp']/100.
    require(min(u.min(),v.min())>e and max(u.max(),v.max())<=1.-e
            and min(a.min(),b.min())>0.,'Positive rates')
    def rate(x,y):
        return .5*(y-x)*(a/x+b/y)
    g = b-a
    # This term increases in the second rate and decreases in the first.
    lo,hi = rate(u+e,v-e),rate(u-e,v+e)
    x,y = rate(u,v),.5*(u+v)*(b/v-a/u)
    np.testing.assert_allclose(g,x+y,rtol=0.,atol=1.e-9)
    require(np.all(lo<=x) and np.all(x<=hi),'Rate bounds')
    return np.stack([g,x,y,lo,hi,g-hi,g-lo],axis=-1)/a.sum()


def validate(v):
    check_hashes(v,FILES)
    ref = ss.validate(read(ss.OUT))['observed']['primary']
    require(v['plan']==PLAN and v['names']==NAMES and v['months_up']==ref['higher'][2],'Scope')
    a = np.asarray(v['components'])
    require(a.shape==(3,7) and np.isfinite(a).all(),'Route coverage')
    np.testing.assert_allclose(a.sum(0),v['total'],rtol=0.,atol=1.e-12)
    for j,k in [(1,2),(3,6),(4,5)]:
        np.testing.assert_allclose(a[:,j]+a[:,k],a[:,0],rtol=0.,atol=1.e-12)
    require(np.all(a[:,3]<=a[:,1]) and np.all(a[:,1]<=a[:,4]),'Bounds')
    return v


def run(base,night,out):
    private_directory(out)
    a,b,u,v = inputs(base,night)
    x = terms(a,b,u,v)
    details = [dict(early=PLAN['early'][i],late=t,route=k,**dict(zip(NAMES,x[i,j],strict=True)))
               for i,t in enumerate(PLAN['late']) for j,k in enumerate(PLAN['routes'])]
    result = validate(dict(sha256_lf=fingerprints(FILES),plan=PLAN,names=NAMES,
                      components=x.sum(0).tolist(),total=x.sum((0,1)).tolist(),
                      months_up=int((b.sum(1)>a.sum(1)).sum()),
                      up=(b>a).sum(0).tolist(),rate_up=(v>u).sum(0).tolist()))
    return finish(out,result,{'changes.csv':details})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','night','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.base,a.night,a.out)
    if a.publish:
        write_json(OUT,v)
