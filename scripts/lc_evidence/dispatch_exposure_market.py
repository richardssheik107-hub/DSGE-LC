"""#715. Does loosening the common position box improve pricing and inventory?"""
from pathlib import Path
import argparse
import numpy as np
from . import (dispatch_exposure_price as pricing, dispatch_exposure_score as scores,
               dispatch_exposure_release as prior)
from .record import ROOT, require, read, fingerprints, write_json

REG=ROOT/'references/lc_evidence_dispatch_exposure_market_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_exposure_market_20261228.json'
FILES=list(dict.fromkeys([*prior.FILES,prior.PUBLIC,*pricing.FILES,*scores.FILES,REG,Path(__file__).resolve()]))
solve=prior.solve
ARMS=('D','candidate')


def signature():
    return prior.canonical(fingerprints(FILES))


def extract(t,x,v,j):
    m=scores.market.original(t,x,v,j)
    z=pricing.extract(t,x,v,j)
    scores.same(z['logbasis'],m['basis'])
    scores.same(z['inventory'],m['stock'])
    scores.same(z['gate'],m['gate']/m['prev_q'])
    return m,z


def gather(base,root):
    saved=read(prior.PUBLIC)
    prior.verify(saved)
    require(saved['summary']['passed']==176,'No conditional scoring after a failed solve')
    trial=prior.review(root)
    require(prior.summarize(trial)==saved['summary'],'Unchanged complete trials')
    data={arm:[] for arm in ARMS}
    priced={arm:[] for arm in ARMS}
    stream=solve.inputs.stream(base,root,'B',0,1)
    for index,date in enumerate(solve.DAYS):
        values={arm:[] for arm in ARMS}
        for k in range(8):
            day,pair,j,t,(x,v),seal,r,key=next(stream)
            folder,h,row=trial[date,k]
            require((day,pair)==(date,k) and h['original']==seal and row['passed'],'Matched D opening')
            X,V=solve.load(folder,row['sha'])
            np.testing.assert_array_equal(X[0],x[0])
            with solve.model.installed(t,'both'):
                values['D'].append(extract(t,x,v,j))
                with solve.rule.installed(t) as limits:
                    require(h['limits']==limits,'Exact high allowance')
                    values['candidate'].append(extract(t,X,V,j))
        for arm,pieces in values.items():
            for c,col in enumerate((data,priced)):
                col[arm].append({key:np.concatenate([item[c][key] for item in pieces]) for key in pieces[0][c]})
        print('exposure comparison',index+1,flush=True)
    require(next(stream,None) is None,'No other target')
    return data,priced


def compare(body):
    m=body['pricing']
    rmse=m['candidate']['all']['score']['rmse']
    balances=body['balance']['current']['build']
    return dict(less_than_D=rmse<m['D']['all']['score']['rmse'],
                less_than_zero=rmse<m['zero']['all']['rmse'],
                lower_build_error=balances['candidate']['mae']<balances['D']['mae'],
                joint_close_gain=body['market']['candidate']['joint_close']>body['market']['D']['joint_close'])


def project(base,root):
    stamp=signature()
    truth,_=scores.out.spread.f.advance.trace.load(root)
    obs=scores.out.survey.observed(base,truth,solve.DAYS)
    data,priced=gather(base,root)
    result=dict(id=715,source=stamp,pricing=pricing.summary(priced,truth),**scores.score(data,truth,obs))
    result['comparison']=compare(result)
    return result


def verify(data):
    p=read(REG)
    saved=read(prior.PUBLIC)
    prior.verify(saved)
    require(saved['summary']['passed']==176 and data['id']==p['id']==715 and
            data['source']==signature() and p['distance']==.01 and p['tol']==1.e-8 and p['direction']==1.e-10,
            'All original checks and thresholds')
    scores.check(data)
    prices=data['pricing']
    pricing.check(prices)
    baseline=read(pricing.settlement.PUBLIC)
    for key in pricing.GROUPS:
        require(prices['D'][key]==baseline['panels']['D'][key] and prices['zero'][key]==baseline['zero'][key],
                'Reproduce #710 on the original price clock')
    for arm in ARMS:
        score=prices[arm]['all']['score']
        scores.same(score['rmse'],data['market'][arm]['rmse'][3])
        require(score['matches']==data['market'][arm]['direction'][3],'Same quotation direction')
    require(data['comparison']==compare(data),'All performance contrasts retained')
    return prior.canonical(data)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    checked=None
    if args.publish:
        require(data is not None,'Private review before publication')
        checked=verify(data)
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',checked or verify(result))
