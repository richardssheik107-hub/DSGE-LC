"""Is the mismatch between two survey series consistent with an end-of-month cutoff?"""
import argparse
from pathlib import Path

import numpy as np

from . import market_joint as mj
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,intake,private_directory,
                     read,require,rows,write_json)

OUT = VERIFY/'lc_evidence_survey_clock_20261225.json'
FILES = list(dict.fromkeys([*mj.FILES,mj.OUT,Path(__file__).resolve()]))
PLAN = dict(anchor='Mysteel stated month, 2024-05..2025-08. SMM end label around that month.',
            periods=15, offsets=['prior_month',*map(str,range(-4,5)),'next_month'],
            sensitivity='Also start levels at 2024-09. The early text and chart disagree in section 48b.',
            quote='10',fields=['survey','same_q','same_p','basis_partial','next_q','prior_q'],
            scope='Exploratory. Late SMM labels are leads, never dated as known in the survey month.',
            omit='Drop either one formed pair or both changes touching the same endpoint index. No bridging.',
            common14='Compare Mysteel growth in Jun 2024 to Jul 2025 with SMM at t and t+1.')


def sources(base):
    directory = base/'续期联合_20261223/市场核验B'
    archive = read(mj.OUT)
    calendar = rows(directory/'calendar.csv',archive['local_sha256']['calendar.csv'])
    by = {v['month']:v for v in calendar if v['slot']==PLAN['quote']}
    months = mj.DATES[:16]
    require(len(by)==17 and all(by[t]['matched']=='True' for t in months),'Market range')
    level = np.log(np.array([[float(by[t][k]) for t in months]
                            for k in ('spot','cpi','close','q','mysteel','smm')]))
    p,c,f,q,steel,orig = level
    goods = np.column_stack((np.diff(p-c),np.diff(q),(f-p)[1:]))
    raw = intake(base/'第一阶段_产业依据与方程检验/研究复核','lc_inventory.csv')
    dates = [r['date'] for r in raw]
    require(dates==sorted(set(dates)),'Unique survey labels')
    S = np.log([float(r['smelter_t']) for r in raw])
    require(np.isfinite(S).all(),'Weekly stocks')
    def last(d):
        return max(i for i,v in enumerate(dates) if v[:7]==d)
    ids = np.array([last(t) for t in months])
    require(all(dates[i]==by[t]['survey'] for t,i in zip(months,ids,strict=True)),'End of month')
    np.testing.assert_array_equal(S[ids],orig)
    positions = {'prior_month':np.array([last(str(np.datetime64(t)-1)) for t in months]),
                 'next_month':np.array([last(str(np.datetime64(t)+1)) for t in months])}
    positions.update({str(k):ids+k for k in range(-4,5)})
    require(all(min(v)>=0 and max(v)<len(S) and (np.diff(v)>0).all() for v in positions.values()),'Common support')
    return goods,np.diff(steel),dates,S,positions,archive['local_sha256']['calendar.csv']


def corr(x,y):
    a,b = x-np.mean(x),y-np.mean(y)
    require(len(a)>=3 and np.linalg.norm(a)*np.linalg.norm(b)>1.e-12,'Nondegenerate')
    return float(a@b/np.linalg.norm(a)/np.linalg.norm(b))


def profile(x,d,g):
    p,q,b = g.T
    H = np.column_stack([np.ones(len(g)),p,q])
    Z = np.column_stack([x,b])
    a,v = (Z-H@np.linalg.lstsq(H,Z,rcond=None)[0]).T
    return [corr(x,d),corr(x,q),corr(x,p),corr(a,v),corr(x[:-1],q[1:]),corr(x[1:],q[:-1])]


def stability(x,d):
    i = np.arange(len(d))
    one = [corr(x[i!=k],d[i!=k]) for k in i]
    both = []
    for k in range(len(d)+1):
        keep = (i!=k)&(i+1!=k)
        both.append(corr(x[keep],d[keep]))
    return [min(one),max(one),min(both),max(both)]


def filtered(x,d):
    """Same-label covariances of direction, persistence and monthly reversal."""
    def info(a,b):
        return [float(np.cov(a,b)[0,1]),corr(a,b)]
    return dict(concurrent=info(x,d),after=info(x[1:],d[:-1]),before=info(x[:-1],d[1:]),
                reversal=info(np.diff(x),np.diff(d)),
                accumulated=info(x[1:]+x[:-1],d[1:]+d[:-1]))


def cutouts(x,d):
    n = len(x)
    i = np.arange(n-1)
    out = []
    for t in range(n+1):
        ok = (i!=t)&(i+1!=t)&(i+2!=t)
        a,b = x[:-1][ok],x[1:][ok]
        c,e = d[:-1][ok],d[1:][ok]
        out.append([corr(b-a,e-c),corr(a+b,c+e),corr(b,c)-corr(a,e)])
    return np.column_stack((np.min(out,0),np.max(out,0))).tolist()


def study(base,out):
    private_directory(out)
    g,d,dates,S,idx,sha = sources(base)
    dates = np.array(dates,dtype='datetime64[D]')
    hist,grid = [],[]
    for tag in PLAN['offsets']:
        labels = dates[idx[tag]]
        shift = (labels-dates[idx['0']]).astype(int)
        x = np.diff(S[idx[tag]])
        grid.append(dict(tag=tag,span=[int(min(shift)),int(max(shift))],values=profile(x,d,g),
                         omit=stability(x,d),common14=corr(x[:-1],d[:-1])))
        for j,t in enumerate(labels):
            hist.append(dict(rule=tag,reference=mj.DATES[j],date=str(t),days=int(shift[j])))
    aligned,moved = [np.diff(S[idx[t]]) for t in ('0','next_month')]
    np.testing.assert_array_equal(moved[:-1],aligned[1:])
    j = np.arange(14)
    required = []
    for k in range(16):
        # Omit a physical month jointly at both institutions and all dates that use it.
        # Restrict to the first fourteen observations, including the bridge at t+1.
        active = (j!=k)&(j+1!=k)&(j+2!=k)
        required.append(corr(moved[:14][active],d[:14][active])-corr(aligned[:14][active],d[:14][active]))
    delta = np.diff(S)
    share = []
    heads = idx['0']
    # Follow a common increment to the next month's last label. The remainder after
    # four labels can include a fifth report. Components use one fixed denominator.
    all_next = np.diff(S[idx['next_month']])
    full = all_next-all_next.mean()
    den = np.linalg.norm(full)*np.linalg.norm(d-d.mean())
    used = np.zeros(len(d))
    for k in range(4):
        inc = delta[heads[1:]+k]
        used += inc
        share.append(float((d-d.mean())@inc/den))
    share.append(float((d-d.mean())@(all_next-used)/den))
    require(abs(sum(share)-corr(all_next,d))<1.e-12 and len(d)==PLAN['periods'],'Weekly accounting')
    return finish(out,dict(plan=PLAN,sha256_lf=fingerprints(FILES),calendar=sha,
                  grid=grid,filters=filtered(aligned,d),drop_level=cutouts(aligned,d),
                  late=filtered(aligned[4:],d[4:]),mysteel=profile(d,d,g),omit_common=required,contributions=share,
                  remainder_months=int(np.count_nonzero(idx['next_month'][1:]-heads[1:]>4))),
                  {'calendar.csv':hist})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['calendar']==read(mj.OUT)['local_sha256']['calendar.csv'] and
            [r['tag'] for r in v['grid']]==PLAN['offsets'],'Source or schedule')
    require(len(v['omit_common'])==16 and len(v['contributions'])==5 and
            abs(sum(v['contributions'])-v['grid'][-1]['values'][0])<1.e-12,'Components')
    for r in v['grid']:
        require(len(r['values'])==6 and max(abs(x) for x in r['values']+r['omit'])<=1.00000001 and
                r['omit'][0]<=r['omit'][1] and r['omit'][2]<=r['omit'][3],'Pair statistics')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('base','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    rec = validate(study(a.base,a.out))
    print(rec['contributions'],rec['omit_common'])
    for r in rec['grid']:
        print(r['tag'],r['span'],np.round([r['common14'],*r['values'],*r['omit']],4))
    print('Mysteel',rec['mysteel'])
    if a.publish:
        write_json(OUT,rec)
