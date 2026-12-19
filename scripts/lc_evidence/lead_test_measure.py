"""Observation calendars, matched futures errors and exact finite linear moments."""
from pathlib import Path

import numpy as np

from . import lead_test_solver as bank, pq_lag as lag, price_window as pw, settle_test as st
from .record import close,read,require,rows,months

g=bank.g
FILES=list(dict.fromkeys([*bank.FILES,*lag.FILES,lag.OUT,*pw.FILES,pw.OUT,*st.FILES,
                          st.REF,Path(__file__).resolve()]))
PLAN=bank.PLAN
NAMES=PLAN['moments']
QUOTES=np.arange(47,68)


def shape(x):
    """Ratios of expected sample moments. The two lag directions differ."""
    scale=np.sqrt(x[0]*x[1])
    return x/np.array([x[0],x[1],scale,x[0],x[1],scale,scale])


def qualitative(s):
    return bool(np.min(s[2:5])>0 and s[5]>s[6]>0)


def vector(a,b):
    """Direct check, without any implicit assumption about a stationary mean."""
    u,v=[x-x.mean(axis=0) for x in [a,b]]
    cross=lambda x,y:np.sum(x*y)/(len(a)-1)
    return np.array([cross(u,u),cross(v,v),cross(u,v),cross(u[:-1],u[1:]),
                     cross(v[:-1],v[1:]),cross(u[:-1],v[1:]),cross(v[:-1],u[1:])])


def empirical(base):
    raw=pw.ps.po.sp.sc.em
    before=raw.validate(read(raw.OUT))
    name='月度背景.csv'
    path=base/'第一阶段_产业依据与方程检验/研究复核/第一阶段交付_20261217'/name
    table=rows(path,before['private_panels'][name])
    idx=[x['month'] for x in table]
    require(idx==months('2020-01','2025-09'),'Empirical calendar')
    cpi=pw.rates.cpi()
    levels=np.log([[float(x['monthly_spot'])/cpi[x['month']][0],float(x['book_t'])] for x in table])
    prior=pw.validate(read(pw.OUT))['core']
    target=[]
    for (lo,hi),name in zip(PLAN['dates'],['early','late'],strict=True):
        delta=np.diff(levels[lo:hi],axis=0)
        raw=vector(*delta.T)
        s=shape(raw)
        saved=next(t for t in prior if t['volume']=='national' and t['period']==name)
        require(len(delta)==saved['n'],'Change count')
        close(saved['corr'],s[2],1e-12)
        close(saved['slope'],raw[2]/raw[1],1e-12)
        if name=='late':
            require(np.max(abs(s-lag.validate(read(lag.OUT))['target']))<1.e-11,'Late target')
        target.append(dict(name=name,n=len(delta),shape=s.tolist(),sd=np.sqrt(raw[:2]).tolist(),
                           slope=float(raw[2]/raw[1]),qualitative=qualitative(s)))
    return target,levels


def lag_check(change,basis):
    """Split full-sample centered lag covariance into spread and ex-post error terms."""
    require(change.shape==basis.shape and len(basis)>=3,'Interval sequence')
    d,b=change-change.mean(axis=0),basis-basis.mean(axis=0)
    innovation=change-basis
    v=d-b
    den=np.sum(d*d)
    cross=lambda x,y:float(np.sum(x*y)/den)
    whole=cross(d[:-1],d[1:])
    carried=cross(d[:-1],b[1:])
    unexplained=cross(d[:-1],v[1:])
    close(whole,carried+unexplained,1e-12)
    uncentered=float(np.sum(change[:-1]*innovation[1:])/np.sum(change**2))
    return dict(n=len(d),lag=whole,spread=carried,residual=unexplained,
                sd_ratio=float(np.sqrt(np.sum(b*b)/den)),
                rms_ratio=float(np.sqrt(np.sum(basis**2)/np.sum(change**2))),
                rms_change=float(np.sqrt(np.sum(change**2)/len(change))),
                rms_error=float(np.sqrt(np.sum(innovation**2)/len(d))),
                lag_error_raw=uncentered)


def basis_history(base,levels):
    proof=st.verify()
    f=base/'联合检验_20261219/期现/独立复算/dates.csv'
    origins=rows(f,proof['local_sha256']['dates.csv'])
    direct=sorted((r for r in origins if r['quote']=='10th'),key=lambda r:r['month'])
    panel=[x for x in pw.ps.po.sp.sc.panel(base) if x['settle']]
    require([x['month'] for x in direct]==st.MONTHS and len(panel)==len(direct)==len(QUOTES)
            and sum(x['month'] in st.HOLD for x in direct)==9,'Expiry interval coverage')
    dates=months('2020-01','2025-09')
    for j,(idx,d,row) in enumerate(zip(QUOTES,direct,panel,strict=True)):
        require(d['day']==row['quote_date'] and d['day'][:7]==dates[idx] and
                d['end'][:7]==dates[idx+1] and d['contract']==row['contract'],'Roll identity')
        for key in ['close','settle','spot']:
            close(float(d[key]),float(row[key]),1e-10)
        if j:
            require(d['day']==direct[j-1]['end'],'No calendar mismatch')
            close(float(d['spot']),float(direct[j-1]['expiry']),1e-10)
    def values(k):
        return np.log([float(r[k]) for r in direct])
    nominal=values('expiry')-values('spot')
    monthly=levels[QUOTES+1,0]-levels[QUOTES,0]
    results=[]
    detail=[]
    for price in ['close','settle']:
        b=values(price)-values('spot')
        for rule,d in [('matched_nominal',nominal),('month_proxy',monthly)]:
            for sub,i,j in [('all',0,21),('first',0,12),('last',12,21)]:
                results.append(dict(price=price,rule=rule,group=sub,**lag_check(d[i:j],b[i:j])))
            for k,x in enumerate(direct):
                detail.append(dict(price=price,rule=rule,origin=x['day'],end=x['end'],
                                   change=d[k],basis=b[k],difference=d[k]-b[k]))
    return results,detail


def stacked(h):
    t=len(h)
    out=np.zeros((t,t,h.shape[1],h.shape[2]))
    for i in range(t):
        out[i,:i+1]=h[i::-1]
    return out


def basis_expected(y):
    """Rational-expectations identity on the linear log-deviation scale."""
    p,f=y[:,:,:,0],y[:,:,:,2]
    d=p[QUOTES+1]-p[QUOTES]
    b=f[QUOTES]-p[QUOTES]
    check=lag_check(d,b)
    v=d-b
    residual=v.copy()
    residual[np.arange(len(v)),QUOTES+1]-=p[0,0]
    gap=float(np.max(abs(residual)))
    require(gap<1e-10 and abs(check['lag_error_raw'])<1e-9,'Forecast innovation identity')
    # The nonzero centered residual term can arise from demeaning with future surprises.
    predictable=float(np.sum(d[:-1]*d[1:])/np.sum(d*d))
    close(predictable,float(np.sum(d[:-1]*b[1:])/np.sum(d*d)),1e-9)
    require(abs(predictable)<=check['rms_ratio']+1.e-9,'Predictability bound')
    return dict(**check,pricing=gap,raw_lag=predictable)


def annual(y,lo,hi,target):
    x=np.diff(y[lo:hi,:hi,:,:2],axis=0)
    p,q=[x[:,:,:,i] for i in (0,1)]
    raw=vector(p,q)
    s=shape(raw)
    norm=np.array(target['sd'])
    z=lag.forms(p/norm[0],q/norm[1])
    total=z.trace(axis1=1,axis2=2)
    require(np.max(abs(shape(total)-s))<1e-11,'Sample shape or lag order')
    goal=np.asarray(target['shape'])
    scale=np.sqrt(raw[:2])/norm
    result=dict(rho=float(s[2]),r=float(raw[2]/raw[1]),lag_p=float(s[3]),lag_q=float(s[4]),
                p_leads=float(s[5]),q_leads=float(s[6]),sd_p=float(scale[0]),sd_q=float(scale[1]),
                qualitative=qualitative(s),shape_error=float(max(abs(s-goal))),
                error=float(max(abs(total-goal))))
    cov=raw[2]
    den=np.sqrt(raw[0]*raw[1])
    decomp=[vector(p[:,:,j],q[:,:,j]) for j in range(p.shape[2])]
    require(np.max(abs(np.sum(decomp,axis=0)-raw))<1e-13,'Shock add-up')
    for j,key in enumerate(['omega','m','pj']):
        result[key]=float(decomp[j][2]/den)
        result[key+'_lead']=float(decomp[j][5]/den)
    close(sum(result[k] for k in ('omega','m','pj')),cov/den,1e-11)
    return result,z
