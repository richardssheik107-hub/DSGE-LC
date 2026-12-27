"""#650. Minimum flexible cut for a *single* original history at each actual build date."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_stock_reach as prior
from .record import ROOT, read, require, digest, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_flex_support_20261228.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_flex_support_20261228.json'
FILES = [*prior.FILES,prior.PUBLIC,REG,Path(__file__).resolve()]
EPS = read(REG)['threshold']
CAPS = (0.,.1,.25,.5,1.)
FAIL = ('no_sign','too_low','too_high','disjoint')
CASES = ('customer_range','observed_production')
SCREENS = ('all','same_signs')
market = prior.market
dist = prior.dist


def cut(lo,hi,flex,amount,mask):
    lo,hi,flex,mask = map(np.asarray,(lo,hi,flex,mask))
    require(lo.ndim==1 and lo.size and lo.shape==hi.shape==flex.shape==mask.shape and
            mask.dtype.kind=='b' and np.isfinite([lo,hi,flex]).all() and np.isfinite(amount)
            and amount>EPS and (lo<=hi).all() and flex.min()>=0.,'Aligned finite envelopes')
    if not mask.any():
        return 'no_sign',None
    lo,hi,flex = lo[mask],hi[mask],flex[mask]
    if (lo>amount+EPS).all():
        return 'too_high',None
    if (hi+flex<amount-EPS).all():
        return 'too_low',None
    active = lo<=amount+EPS
    if (hi[active]>=amount-EPS).any():
        return 'ok',0.
    possible = active & (flex>0.) & (hi+flex>=amount-EPS)
    if not possible.any():
        return 'disjoint',None
    return 'ok',min(1.,float(((amount-EPS-hi[possible])/flex[possible]).min()))


def audited(x,q,amount,mask,number):
    lo,hi = prior.options(x,q)[number]
    answer,r = cut(lo,hi,x[:,6],amount,mask)
    # Cross-check with four explicitly enumerated ownership conventions per branch.
    corners = x[:,1,None]+x[:,2:4]@prior.CORNERS.T
    if number==2:
        corners += (q-x[:,4])[:,None]
    valid = mask & (corners.min(1)<=amount+EPS)
    upper,qty = corners.max(1)[valid],x[valid,6]

    def reaches(s):
        return bool((upper+s*qty>=amount-EPS).any())

    require(reaches(1.)==(answer=='ok'),'Coverage via independent endpoint test')
    if r is not None:
        a,b = 0.,1.
        for _ in range(50):
            middle = (a+b)/2.
            if reaches(middle):
                b = middle
            else:
                a = middle
        require(abs(r-b)<=EPS,'Independent minimum fraction')
    hits = [reaches(s) for s in CAPS]
    for s,hit in zip(CAPS,hits,strict=True):
        require(hit==(r is not None and s>=r) or (r is not None and abs(r-s)<=EPS),
                'Original cap has the same outcome')
    return answer,r,hits


def tally(cases):
    require(len(cases)==11,'Every actual build date')
    hits = np.array([row[2] for row in cases],dtype=int).sum(0).tolist()
    failures = {key:sum(row[0]==key for row in cases) for key in FAIL}
    return dict(hits=hits,failures=failures,
                worst=max(r for _,r,_ in cases) if hits[-1]==11 else None)


def evaluate(rows,survey,truth):
    out = {c:{key:[] for key in SCREENS} for c in CASES}
    for i,d in enumerate(market.DATES):
        q,amount = survey[d][:2]
        if amount<=EPS:
            continue
        require(len(rows[d])==8,'Every opening')
        y,x = [np.concatenate(parts) for parts in zip(*rows[d],strict=True)]
        columns = [0,1,3]
        match = (prior.directions(y[:,columns])==prior.directions(truth[i,columns])).all(1)
        for number,c in enumerate(CASES,1):
            for key,mask in zip(SCREENS,(np.ones(len(x),dtype=bool),match),strict=True):
                out[c][key].append(audited(x,q,amount,mask,number))
    return {c:{key:tally(vals) for key,vals in table.items()} for c,table in out.items()}


def code():
    return dist.clock.timing.prior.hash_object(fingerprints(FILES))


def project(base,root):
    stamp = code()
    receipt = read(prior.PUBLIC)
    prior.verify(receipt)
    earlier = read(dist.PUBLIC)
    summary = read(root/'pool625.json')
    require(summary['sha256_lf']==fingerprints(dist.pool.FILES),'Signed private sources')
    a,b = [market.old.score.seq.market.panel(base.parent,e) for e in ('A','B')]
    truth = market.market.observed(a,market.DATES,'steel')
    np.testing.assert_array_equal(truth,market.market.observed(b,market.DATES,'steel'))
    survey = {d:market.old.physical.survey(a[d],0.).tolist() for d in market.DATES}
    require(survey=={d:market.old.physical.survey(b[d],0.).tolist() for d in market.DATES},
            'No changed observations')
    output = {}
    for rule in dist.pool.RULES:
        f,g = root/'hull617'/(rule+'.json'),root/'score608/both'/(rule+'.json')
        require(summary['sources'][rule]==digest(f) and read(f)['seals']['both']==digest(g),
                'Private receipts')
        record = read(g)
        require(record['sha256_lf']==fingerprints(market.FILES) and record['survey']==survey,
                'Same physical observations')
        panel = prior.pull(base,root,rule)
        for arm,rows in panel.items():
            k = arm+'_'+rule
            original = record['means'] if arm=='both' else record['references']['571']
            fields = record['fields' if arm=='both' else 'source_fields']
            check = prior.evaluate(rows,original,fields,truth,survey,earlier['series'][k]['inventory'])
            require(check==receipt['series'][k],'Same full #646 distribution')
            output[k] = evaluate(rows,survey,truth)
        print('same-branch checks',rule,flush=True)
    require(code()==stamp,'Unchanged software')
    return dict(id=650,sha256_lf=stamp,dates=22,builds=11,caps=list(CAPS),series=output)


def verify(data):
    old = read(prior.PUBLIC)
    prior.verify(old)
    require(data['id']==650 and data['sha256_lf']==code() and data['dates']==22 and
            data['builds']==11 and data['caps']==list(CAPS) and set(data['series'])==set(old['series']),
            'Same rules and window')
    for k,panel in data['series'].items():
        require(set(panel)==set(CASES),'Both production treatments')
        for name,row in panel.items():
            require(set(row)==set(SCREENS) and row['all']['failures']['no_sign']==0 and
                    row['all']['hits'][0]==old['series'][k]['history'][name]['inside'] and
                    row['all']['hits'][-1]<=11-old['series'][k]['history'][name]['beyond_flex'],
                    'Original intervals and endpoint limits')
            for sub in row.values():
                hits,failures,worst = sub['hits'],sub['failures'],sub['worst']
                require(len(hits)==len(CAPS) and hits==sorted(hits) and set(failures)==set(FAIL)
                        and all(type(v) is int and 0<=v<=11 for v in [*hits,*failures.values()])
                        and hits[-1]+sum(failures.values())==11 and (worst is None)==(hits[-1]<11),
                        'Every date accounted for')
                if worst is not None:
                    require(0.<=worst<=1. and all((n==11)==(s>=worst) or abs(worst-s)<=EPS
                            for s,n in zip(CAPS,hits,strict=True)),'Worst minimum over complete support')
            require(np.less_equal(row['same_signs']['hits'],row['all']['hits']).all(),
                    'Joint screen cannot improve coverage')
        require(len({row['same_signs']['failures']['no_sign'] for row in panel.values()})==1,
                'Never recode signs with ex-post quantity')
    return dist.clock.timing.prior.hash_object(data)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--private',type=Path)
    cli.add_argument('--publish',action='store_true')
    args=cli.parse_args()
    require(bool(args.base)==bool(args.private),'Both private archives')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private replay required')
        verify(data)
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    signed=read(PUBLIC)
    if data is not None:
        require(signed==data,'Same private cases')
    print('Verified local histories' if data else 'Portable checks',verify(signed))
