"""Window and calendar sensitivity of domestic monthly price and output co-movement."""
import argparse
from calendar import monthrange
from itertools import product
from pathlib import Path

import numpy as np

from . import price_sample as ps,rates
from .record import (HERE,VERIFY,read,rows,months,close,check_hashes,
                     require,finish,private_directory,fingerprints)

SCOPE=HERE/'price_window_scope.json'
PLAN=read(SCOPE)
OUT=VERIFY/'lc_evidence_price_window_20261219.json'
FILES=[*ps.FILES,ps.OUT,rates.NBS,rates.CHAIN,Path(rates.__file__).resolve(),SCOPE,Path(__file__).resolve()]


def score(p,q):
    v=float(q.var(ddof=1))
    return dict(n=len(p),corr=float(np.corrcoef(p,q)[0,1]),slope=float(np.cov(p,q)[0,1]/v),
        matches=int((np.sign(p)==np.sign(q)).sum()),sd_p=float(p.std(ddof=1)),sd_q=v**.5)


def calendar(x,k):
    return np.array([y-x[k==m].mean() for y,m in zip(x,k)])


def run(base,out):
    sig=fingerprints(FILES)
    first=ps.po.sp.sc.em
    before=first.validate(read(first.OUT))
    data=rows(base/'第一阶段_产业依据与方程检验/研究复核/第一阶段交付_20261217/月度背景.csv',
              before['private_panels']['月度背景.csv'])
    dates=[r['month'] for r in data]
    require(dates==months('2020-01','2025-09'),'Monthly background')
    cpi=rates.cpi()
    def vector(k):
        return np.array([float(r[k]) for r in data])
    price=vector('monthly_spot')
    real=price/np.array([cpi[d][0] for d in dates])
    q=vector('book_t')
    aug=q+vector('net_t')
    days=np.array([monthrange(int(d[:4]),int(d[5:]))[1] for d in dates])
    require(min(aug)>0 and min(real)>0 and min(q)>0,'Positive measures')
    month=np.array([int(t[5:]) for t in dates[1:]])
    k=np.arange(len(month))
    design={'all':k>=0,'early':k<33,'late':k>=34,'no_feb_mar':~np.isin(month,[2,3]),
            'within':k>=0}
    panel=[]
    rolling=[]
    v=ps.validate(read(ps.OUT))
    for (unit,x),(mode,y) in product({'real':real,'nominal':price}.items(),
                                        {'national':q,'day':q/days,'with_net':aug}.items()):
        a,b=np.diff(np.log(x)),np.diff(np.log(y))
        for name,mask in design.items():
            p,r=(calendar(a,month),calendar(b,month)) if name=='within' else (a[mask],b[mask])
            panel.append(dict(price=unit,volume=mode,period=name,**score(p,r)))
        for i in range(35):
            z=score(a[i:i+34],b[i:i+34])
            rolling.append(dict(price=unit,volume=mode,first=dates[i],last=dates[i+34],**z))
    core=[r for r in panel if r['price']=='real']
    w=[r for r in rolling if r['price']=='real' and r['volume']=='national']
    close(w[-1]['slope'],v['empirical'],1e-8)
    m=dict(core=core,windows=len(w),positive=sum(x['corr']>0 for x in w),
           exceeds=sum(x['slope']>v['maximum'] for x in w),
           lo=min(w,key=lambda t:t['corr']),hi=max(w,key=lambda t:t['corr']),
           earliest=w[0],latest=w[-1],calendar=PLAN)
    rec=dict(summary=m,sha256_lf=sig)
    validate(rec)
    return finish(private_directory(out),rec,{'windows.csv':rolling,'calendar.csv':panel})


def validate(rec):
    check_hashes(rec,FILES)
    m=rec['summary']
    require(m['calendar']==PLAN and m['windows']==35 and len(m['core'])==15 and
            m['earliest']['last']=='2022-11' and m['latest']['first']=='2022-11' and
            m['positive']<=35 and m['exceeds']<=35,'Window coverage')
    return m


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['base','out']:
        p.add_argument('--'+k,type=Path)
    x=p.parse_args()
    require(bool(x.base)==bool(x.out),'Use both paths')
    rec=run(x.base,x.out) if x.base else read(OUT)
    print(validate(rec)['positive'])
