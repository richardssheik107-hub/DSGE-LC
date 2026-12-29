"""#728. The signed financial budget behind the risk premium in #715."""
from pathlib import Path
import argparse
import numpy as np
from . import dispatch_exposure_market as market, dispatch_financing_ledger as ledger
from .record import ROOT, read, require, fingerprints, write_json

PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_financing_ledger_20261229.json'
FILES=list(dict.fromkeys([*market.FILES,market.PUBLIC,*ledger.FILES,Path(__file__).resolve()]))
canonical = market.prior.canonical
solve = market.solve
ARMS=('D','candidate')


def signature():
    return canonical(fingerprints(FILES))


def combine(items):
    return {k:np.concatenate([r[k] for r in items]) for k in ledger.FIELDS}


def check(row):
    require(row['months']==22 and row['addresses']==1856 and set(row['counts'])==set(ledger.FLAGS)
            and all(set(row[key])==set(ledger.FIELDS) for key in ('means','minima','maxima')),
            'All months, paired starts and target addresses')
    for field in ledger.FIELDS:
        lo,avg,hi = (row[key][field] for key in ('minima','means','maxima'))
        require(np.isfinite([lo,avg,hi]).all() and lo<=avg+1.e-12 and avg<=hi+1.e-12,
                'Finite aggregate range')
        if field in ledger.FLAGS:
            n=row['counts'][field]
            require(lo in (0.,1.) and hi in (0.,1.) and type(n) is int and 0<=n<=1856
                    and (hi==0.)==(n==0) and (lo==1.)==(n==1856), 'Binary counts')
    v=row['means']
    ledger._check('Premium accounting',v['premium']-v['position']-v['reinvestment']-v['valuation'],
                  v['reinvestment']-v['bond_price']-v['bond_quantity'],v['h_I']+v['h_D']+v['h_F'])
    require(row['minima']['collateral_slack']>0. and
            row['counts']['ordered']+row['counts']['tied']<=1856,'Conditional pricing support')


def verify(data):
    prior=read(market.PUBLIC)
    market.verify(prior)
    require(data['id']==728 and data['source']==signature() and set(data['arms'])==set(ARMS),
            'Original #715 exposures')
    for arm in ARMS:
        row=data['arms'][arm]
        check(row)
        p=prior['pricing'][arm]['all']['means']
        ledger._check('Same pricing and valuation means',row['means']['premium']-p['premium'],
                      row['means']['valuation']-p['limit_F'],
                      row['means']['position']+row['means']['reinvestment']-p['risk_F'])
    return canonical(data)


def project(base,root,edition):
    stamp=signature()
    trial=market.prior.review(root)
    require(market.prior.summarize(trial)==read(market.prior.PUBLIC)['summary'],
            'Original reviewed controls')
    panels={k:[] for k in ARMS}
    stream=solve.inputs.stream(base,root,edition,0,1)
    for day in solve.DAYS:
        rows={k:[] for k in ARMS}
        for pair in range(8):
            date,k,j,t,(x,v),seal,_,_=next(stream)
            folder,h,r=trial[day,pair]
            require((day,pair)==(date,k) and h['original']==seal and r['passed'],'Matched registered pair')
            X,V=solve.load(folder,r['sha'])
            np.testing.assert_array_equal(X[0],x[0])
            with solve.model.installed(t,'both'):
                rows['D'].append(ledger.extract(t,x,v,j,np.full(3,t.volume)))
                with solve.rule.installed(t) as limits:
                    require(h['limits']==limits,'Same wider cap')
                    rows['candidate'].append(ledger.extract(t,X,V,j,np.full(3,t.volume)))
        for arm in ARMS:
            panels[arm].append(combine(rows[arm]))
        print('month',len(panels['D']),flush=True)
    require(next(stream,None) is None,'No additional dates')
    result=dict(id=728,source=stamp,arms={k:ledger.aggregate(v) for k,v in panels.items()})
    verify(result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--root',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(len(set(map(bool,(args.base,args.root,args.out,args.edition))))==1,'Complete input paths')
    if args.edition:
        require(not args.out.resolve().is_relative_to(ROOT),'Local receipts only')
        data=project(args.base,args.root,args.edition)
        path=args.out/(args.edition+'.json')
        if not path.exists():
            write_json(path,data)
        require(read(path)==data,'Unmodified ledger')
        if args.edition=='B':
            require(read(args.out/'A.json')==data,'Same summary in both editions')
    if args.publish:
        require(args.edition=='B','Publication needs paired private checks')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    if not args.edition or args.publish:
        body=read(PUBLIC)
        require(not args.edition or body==data,'Same public summary')
        print('Verified',verify(body))
