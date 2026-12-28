"""#663. Frozen stocks and conditional production cover, matched on a single branch."""
import argparse
from pathlib import Path
import numpy as np
# Load the shared empirical factory before descending through the long audit chain.
from . import live_tree as _factory
from . import (dispatch_capacity_release as capacity, dispatch_cover_metrics as metrics,
               dispatch_cover_data as data)
from .record import ROOT, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_cover_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_cover_20261228.json'
FILES=list(dict.fromkeys([*capacity.FILES,*metrics.FILES,*data.FILES,REG,Path(__file__).resolve()]))
KEYS=dict(zip(metrics.COLS,('ratio','daily','trailing3','prior3'),strict=True))
LENGTHS=(22,22,20,19)
EXPAND=('2024-11','2025-02')
CASE='2025-11'
EPS=1.e-10
DAYS=capacity.joint.DATES


def signature():
    return capacity.joint.release.hash_object(fingerprints(FILES))


def sign(x):
    return (x>EPS).astype(int)-(x< -EPS).astype(int)


def target(day,observed,y,truth):
    require(y.shape in ((64,4),(512,4)) and truth.shape==(4,),'Complete signed date')
    observed_i,observed_q=observed['dlog_i'],observed['dlog_q']
    capacity.trace.same([observed_q,observed_i],truth[1:3])
    expected=metrics.transform(day,observed['q_lags'],truth[None])
    trial=metrics.transform(day,observed['q_lags'],y)
    direction=sign(y)==sign(truth)
    quantity=sign(y[:,2])
    build=observed_i>EPS
    rows={}
    for label,name in KEYS.items():
        v=observed['dlog_coverage'][name]
        if v is None:
            require(trial[label] is None and expected[label] is None,'Missing denominator')
            continue
        capacity.trace.same(expected[label],v)
        c=trial[label]
        s=sign(c)
        same=s==observed['signs'][name]
        matched=same&direction[:,2]
        all_sign=same&direction.all(1)
        close=all_sign&(abs(c-v)<=.01)&(abs(y-truth)<=.01).all(1)
        rows[label]=dict(build=bool(build),opposite=bool(build and v< -EPS),
             mean_cover=bool(sign(c.mean())==observed['signs'][name]),
             mean_tons_cover=bool(sign(c.mean())==observed['signs'][name] and
                                 sign(y[:,2].mean())==observed['signs']['tonnes']),
             mean_build_down=bool(y[:,2].mean()>EPS and c.mean()< -EPS),
             support=dict(cover=same,tons_cover=matched,all_sign=all_sign,all_close=close,
                          build_down=(quantity>0)&(s<0)))
    return rows


def reduce(table):
    n=len(table)
    out={}
    for k in ('build','opposite','mean_cover','mean_tons_cover','mean_build_down'):
        out[k]=sum(r[k] for r in table)
    out['n']=n
    for k in table[0]['support']:
        values=[r['support'][k] for r in table]
        out[k]=dict(support=int(sum(a.any() for a in values)),mass=round(float(np.mean(
                    [a.mean() for a in values])),4))
    return out


def summarise(obs,truth,series):
    tab={d:target(d,obs[d],y,q) for d,y,q in zip(DAYS,series,truth,strict=True)}
    result={}
    for label in KEYS:
        valid={day:r[label] for day,r in tab.items() if label in r}
        result[label]=dict(all=reduce(list(valid.values())),omit_expansion=reduce(
                            [a for d,a in valid.items() if d not in EXPAND]))
    case=tab[CASE]
    require(all(case[k]['opposite'] for k in ('daily','rolling3','lagged3'))
            and obs[CASE]['signs']['use']==-1,'Frozen retrospective case')
    together=np.logical_and.reduce([case[k]['support']['build_down']
                                   for k in ('daily','rolling3','lagged3')])
    same=case['daily']['support']['all_sign']
    close=case['daily']['support']['all_close']
    result['case']=dict(any=bool(together.any()),with_market=bool((same&together).any()),
                        with_market_close=bool((close&together).any()),
                        means=all(case[k]['mean_build_down'] for k in ('daily','rolling3','lagged3')))
    return result


def project(base,root):
    stamp=signature()
    obs=data.load(base)
    panel=capacity.panel(root)
    actual,_=capacity.trace.load(root)
    body=dict(id=663,source=stamp,series={k:summarise(obs,actual,panel[k]) for k in ('old','new')})
    verify(body)
    return body


def verify(body):
    capacity.joint.verify(read(capacity.joint.PUBLIC))
    require(body['id']==read(REG)['id']==663 and body['source']==signature()
            and set(body['series'])=={'old','new'},'Registered conditional coverage')
    for s in body['series'].values():
        for label,n,inc,opposite in zip(KEYS,LENGTHS,(11,11,11,10),(4,4,1,2),strict=True):
            a=s[label]['all']
            require((a['n'],a['build'],a['opposite'])==(n,inc,opposite),'Catalogue signs and calendar')
            for w in s[label].values():
                require(0<=w['mean_tons_cover']<=w['mean_cover']<=w['n']<=n
                    and 0<=w['all_close']['support']<=w['all_sign']['support']<=w['tons_cover']['support']
                    <=w['cover']['support']<=w['n'],'Same histories and cumulative restrictions')
                for key in ('cover','tons_cover','all_sign','all_close','build_down'):
                    value=w[key]
                    require(0.<=value['mass']<=1. and value['mass']*w['n']<=value['support']+.002,
                            'Within-month probability')
        c=s['case']
        require(all(type(v) is bool for v in c.values()) and c['with_market_close']<=c['with_market']<=c['any'],
                'One pre-identified counterexample')
    return capacity.joint.release.hash_object(body)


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
