"""#671. Can the required shipments respect commitments and staged stocks?"""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_gate_release as earlier, dispatch_gate_cohort as cohort,
               dispatch_gate_lp as lp)
from .record import ROOT, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_cohort_gate_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_cohort_gate_20261228.json'
FILES=list(dict.fromkeys([*earlier.FILES,earlier.PUBLIC,*cohort.FILES,*lp.FILES,REG,Path(__file__).resolve()]))
titles=earlier.titles
ARMS=earlier.ARMS
MODES=cohort.MODES


def signature():
    return titles.advance.hash_object(fingerprints(FILES))


def sample(m,n):
    require(n in (64,512) and m in range(22),'Registered months and branch counts')
    return sorted({0,n-1,(137*m+29)%n})


def one(z,market,truth,arm):
    require(len(z)==len(market) and z.shape[1]==15,'Signed ledger aligned to price rows')
    old=earlier.branch(z[:,8:],market,truth)
    prev,stay=~old['impossible'],old['fixed']
    close=old['quoted']
    result={}
    sign=titles.scoring._sign
    in_band=((sign(market)==sign(truth)) & (abs(market-truth)<=earlier.BAND)).all(1)
    for mode in MODES:
        r=cohort.bounds(z,truth,arm,mode)
        ok,fixed=r['feasible'],r['fixed']
        up,down=ok&~fixed&(r['lo']>=0.),ok&~fixed&(r['hi']<=0.)
        require(np.all(fixed.astype(int)+up+down==ok) and np.all(~ok|prev) and np.all(~fixed|stay)
                and np.all(~in_band|fixed),'Order constraints nested, signed hits retained')
        result[mode]=dict(feasible=ok,fixed=fixed,cut=down,increase=up,excluded=prev&~ok,
                          blocked_q=~r['q_ok'],blocked_stock=~r['stock_ok'],blocked_gate=~r['gate_ok'],
                          quoted_feasible=ok&close,quoted_fixed=fixed&close,
                          quoted_cut=down&close,quoted_increase=up&close)
        prev,stay=ok,fixed
    return result


def project(base,root):
    stamp=signature()
    old=read(earlier.PUBLIC)
    earlier.verify(old)
    data=titles.panel(root)
    markets,_=titles.inputs(root)
    truth,_=titles.advance.trace.load(root)
    titles.joint.stock._survey(base,truth)
    numbers={}
    worst=0.
    checked=0
    for arm in ARMS:
        rows=[]
        for m,(z,y,a) in enumerate(zip(data[arm],markets[arm],truth,strict=True)):
            rows.append(one(z,y,a,arm))
            for ix in sample(m,len(z)):
                for mode in MODES:
                    result=lp.verify(z[ix],a,arm,mode)
                    checked+=1
                    worst=max(worst,result['error'] or 0.)
        numbers[arm]={group:{mode:earlier.summary([r[mode] for r,keep in zip(rows,flags,strict=True) if keep])
                             for mode in MODES} for group,flags in
                      (('all',np.ones(22,bool)),('build',truth[:,2]>earlier.EPS))}
    body=dict(id=671,source=stamp,checked=checked,worst=worst,results=numbers)
    verify(body)
    return body


def verify(body):
    old=read(earlier.PUBLIC)
    earlier.verify(old)
    expected=sum(len(sample(i,8**titles.joint.market.screen.market.market.opening(d)[1]))
                 for i,d in enumerate(titles.DAYS))
    require(body['id']==read(REG)['id']==671 and body['source']==signature() and
            body['checked']==len(ARMS)*len(MODES)*expected and 0<=body['worst']<=lp.ENDPOINT_TOL
            and set(body['results'])==set(ARMS),'Paired analytic and LP checks')
    for arm in ARMS:
        for group,n in (('all',22),('build',11)):
            prev=old['results'][arm][group]
            for mode in MODES:
                cur=body['results'][arm][group][mode]
                require(set(cur)==set('feasible fixed cut increase excluded blocked_q blocked_stock '
                                      'blocked_gate quoted_feasible quoted_fixed quoted_cut quoted_increase'.split()),
                        'Complete order and price partitions')
                if 'feasible' in prev:
                    require((np.asarray(cur['feasible'])<=prev['feasible']).all(),'Tighter order bounds')
                else:
                    a,b,p=prev['impossible']
                    require(cur['feasible'][0]<=n-b and cur['feasible'][1]<=n-a and
                            cur['feasible'][2]<=1.-p+.0011,'Original nonnegative gate bounds')
                for any_day,all_day,mass in cur.values():
                    require(0<=all_day<=any_day<=n and 0<=mass<=1 and
                            all_day/n-.00051<=mass<=any_day/n+.00051,'Order support')
                for k in ('fixed','quoted_feasible','quoted_fixed'):
                    require((np.asarray(cur[k])<=prev[k]).all(),'Nested support')
                before=prev['feasible'][2] if 'feasible' in prev else 1.-prev['impossible'][2]
                require(abs(before-cur['feasible'][2]-cur['excluded'][2])<.0016
                        and abs(sum(cur[w][2] for w in ('fixed','cut','increase'))-cur['feasible'][2])<.0021,
                        'Incremental exclusions and dispatch direction')
                prev=cur
            if arm in ('D','A0'):
                row=body['results'][arm][group]
                require(all(row['rights'][k]==row['exercise'][k] for k in row['rights'] if k!='excluded'),
                        'No postponement in either test')
    return titles.advance.hash_object(body)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
