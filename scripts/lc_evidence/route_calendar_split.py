"""Split nested route/price cross-products using a single set of rounded monthly rates."""
import argparse
from pathlib import Path

import numpy as np

from . import intensity_dimension as ud, panel_choice as pc
from .record import (VERIFY, close, check_hashes, fingerprints, finish, mapped, months,
                     private_directory, read, require, write_json)

OUT = VERIFY/'lc_evidence_route_calendar_split_20261223.json'
FILES = list(dict.fromkeys([*ud.FILES,ud.OUT,*pc.FILES,pc.OUT,Path(__file__).resolve()]))
PLAN = dict(levels=months('2024-05','2025-08'), short=11, long=15, pp=ud.PLAN['rounding_pp'],
            slots=[str(i) for i in range(1,11)]+['mean10'],
            types=['short','long','increment','shift'],
            interpretation='Fixed CPI-adjusted quote slots, plus monthly arithmetic mean of first ten prices. '
            'Survey utilization and implicit denominator. Correlation contributions share both denominators. '
            'All changes computed before omissions; the same rate level enters neighboring changes.')


def load(base):
    ud.validate(read(ud.OUT))
    table = mapped(ud.rd.sr.cost.panel(base),'month')
    bridge = pc.qa.bridge
    price,_,physical = bridge.load(base,base/'排产时点_20261220/库存口径/正式',
                                   bridge.tp.validate(read(bridge.tp.OUT)))
    def col(k):
        return np.array([float(table[d][k]) for d in PLAN['levels']])
    r = np.diff(np.log(col('mica_t')/col('sc_t')))
    np.testing.assert_allclose(physical[1],r,atol=1.e-13,rtol=0.)
    q = price[5:21]
    p = np.diff(np.column_stack([q,np.log(np.exp(q).mean(1))]),axis=0).T
    return (p,r,bracket(col('mica_pct'),col('sc_pct'),PLAN['pp']),
            {k:q[0,9]-q[0,k-1] for k in (1,8)})


def bracket(m,s,d):
    require(np.min([m,s])>d>=0 and np.max([m,s])<=100, 'Valid survey rates')
    return np.array([np.log((m+x)/(s-x)) for x in (-d,0.,d)])


def weights(p,r,ix):
    """Both the centered cross product and the correlation are linear in the second factor
    when the normalizer is held fixed at observed price and observed relative output."""
    z = np.zeros(len(p))
    z[ix] = p[ix]-p[ix].mean()
    n = np.linalg.norm(z)*np.linalg.norm(r[ix]-r[ix].mean())
    require(n>0., 'Nonconstant')
    return z,z/n


def split(v,r,levels):
    require(len(v)==len(r) and levels.shape==(3,len(r)+1), 'Matched windows')
    a = np.diff(np.r_[0.,-v,0.])
    lo,mid,hi = levels
    require(np.all(lo<=mid) and np.all(mid<=hi),'Monthly intervals')
    total = float(v@r)
    center = float(a@mid)
    close(center,float(v@np.diff(mid)),1.e-12)
    lower = float(a@np.where(a>=0,lo,hi))
    upper = float(a@np.where(a>=0,hi,lo))
    return dict(total=total,u=[lower,center,upper],c=[total-upper,total-center,total-lower])


def measure(p,r,levels):
    t = np.arange(len(r))
    short, long = t[:PLAN['short']], t
    x,a = weights(p,r,short)
    y,b = weights(p,r,long)
    entries = {k:split(v,r,levels) for k,v in zip(
        PLAN['types'], [a,b,y-x,b-a], strict=True)}
    dates = PLAN['levels'][1:]
    details = []
    def append(label,date,v):
        q = split(v,r,levels)
        details.append(dict(kind=label,date=date,total=q['total'],u_low=q['u'][0],u=q['u'][1],
                            u_high=q['u'][2],c_low=q['c'][0],c=q['c'][1],c_high=q['c'][2]))
        return q
    deltas = []
    for i in range(len(short),len(long)):
        # Welford update for the centered p-r product, including re-centering of old months.
        w = np.zeros(len(p))
        w[i] = (p[i]-p[:i].mean())*i/(i+1)
        w[:i] = -w[i]/i
        deltas.append(append('add',dates[i],w))
        append('prefix',dates[i],weights(p,r,t[:i+1])[1])
    for field in ('total','u','c'):
        def point(rec):
            return rec[field] if field=='total' else rec[field][1]
        close(sum(map(point,deltas)),point(entries['increment']),1.e-12)
    entries['strongest_negative_update'] = dates[len(short)+int(np.argmin([d['total'] for d in deltas]))]
    entries['deletion'] = {}
    for label,ix in [('short',short),('long',long)]:
        for count in (1,2):
            key = label+'_'+str(count)
            drops = [append(key,dates[j],weights(p,r,np.delete(ix,np.arange(j,j+count)))[1])
                     for j in range(len(ix)-count+1)]
            sign = np.sign(entries[label]['total'])
            entries['deletion'][key] = dict(
                n=len(drops),bounds=[min(d['total'] for d in drops),max(d['total'] for d in drops)],
                sign_change=[dates[i] for i,d in enumerate(drops) if d['total']*sign<=0.],
                max_up=dates[int(np.argmax([d['total'] for d in drops]))],
                max_down=dates[int(np.argmin([d['total'] for d in drops]))])
    return entries,details


def clock(p,r,levels):
    """Change only the price date, grouping the difference by quoted month, not return month."""
    summary,details={},[]
    for label in ('short','long'):
        n=PLAN[label]
        ix=np.arange(n)
        stats=summary[label]={}
        for start in (1,8):
            d=p[9]-p[start-1]
            level=np.cumsum(np.r_[0.,d])
            # The May 2024 price shift is pinned below by the supplied observed level.
            level+=levels[start]
            coef=np.diff(np.r_[0.,r[:n].mean()-r[:n],0.])
            notes=coef*level[:n+1]
            total=float(weights(d,r,ix)[0]@r)
            close(total,float(notes.sum()),1.e-11)
            require(abs(coef.sum())<1.e-12,'Center')
            ids=np.argsort(notes)
            stats[str(start)]=dict(delta=total,largest=PLAN['levels'][int(ids[-1])],
                                   smallest=PLAN['levels'][int(ids[0])])
            for j,z in enumerate(notes):
                details.append(dict(window=label,start=start,end=10,month=PLAN['levels'][j],term=float(z)))
    return summary,details


def validate(v):
    check_hashes(v,FILES)
    ref = read(pc.OUT)
    check_hashes(ref,pc.FILES)
    q=read(pc.qa.OUT)
    check_hashes(q,pc.qa.FILES)
    require(v['plan']==PLAN and list(v['slots'])==PLAN['slots'],'Dates')
    for slot,item in v['slots'].items():
        for label in PLAN['types']:
            rec=item[label]
            u,c=rec['u'],rec['c']
            require(len(u)==len(c)==3 and u==sorted(u) and c==sorted(c),'Range')
            for i in range(3):
                close(u[i]+c[2-i],rec['total'],1.e-12)
        for name,period in [('short','short'),('long','extended')]:
            r=item[name]['total']
            require(abs(r)<=1.+1.e-12,'Correlation')
            if slot!='mean10':
                g=q['sessions'][period]['monthly'][int(slot)-1]
                close(r,g[pc.qa.PR]/np.sqrt(g[pc.qa.R]),1.e-10)
            if slot=='10':
                close(r,ref['targets'][period]['monthly'][6],1.e-10)
            for k in (1,2):
                d=item['deletion'][name+'_'+str(k)]
                require(d['n']==PLAN[name]-k+1 and d['bounds']==sorted(d['bounds']) and
                        all(t in PLAN['levels'][1:d['n']+1] for t in d['sign_change']), 'Drops')
        close(item['long']['total']-item['short']['total'],item['shift']['total'],1.e-12)
        for key in ('u','c'):
            close(item['long'][key][1]-item['short'][key][1],item['shift'][key][1],1.e-12)
    for label in ('short','long'):
        for start in ('1','8'):
            d=v['quote_clock'][label][start]
            require(np.isfinite(d['delta']) and all(d[k] in PLAN['levels'][:PLAN[label]+1]
                    for k in ('largest','smallest')), 'Date anchors')
    return v


def run(base,out):
    private_directory(out)
    p,r,levels,first=load(base)
    v=dict(plan=PLAN,sha256_lf=fingerprints(FILES),slots={})
    details=[]
    for slot,x in zip(PLAN['slots'],p,strict=True):
        result,detail=measure(x,r,levels)
        v['slots'][slot]=result
        details.extend(dict(slot=slot,**row) for row in detail)
    v['quote_clock'],dates=clock(p,r,first)
    return finish(out,validate(v),{'calendar.csv':details,'quote_months.csv':dates})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--publish',action='store_true')
    cli=parser.parse_args()
    result=run(cli.base,cli.out)
    if cli.publish:
        write_json(OUT,result)
