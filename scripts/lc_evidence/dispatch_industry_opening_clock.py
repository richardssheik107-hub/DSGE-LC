"""#875. Limited history-input check. No changes to D's structure, kernel or calibration."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_industry_quote_case as case, dispatch_industry_newbook as book,
               dispatch_industry_curve_tangent as curve)
from .record import ROOT, read, require, fingerprints, digest

REG = ROOT/'references/lc_evidence_dispatch_industry_opening_clock_20261229.json'
FILES = list(dict.fromkeys([*case.FILES,*book.FILES,*curve.FILES,curve.PUBLIC,case.rows.PUBLIC,
                            REG,Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_industry_opening_clock.py']))
NEW = ('2026-01','2025-10')
OLD = case.ARCHIVED
PILOT = NEW[0],0
ARCHIVE = OLD[0],0
save = curve.basis.seal
TOL = 1.e-8


def signature():
    require(read(REG)['id']==875 and NEW==('2026-01','2025-10') and
            all(d in case.CANDIDATES for d in NEW),'Locked D10 stress and adverse control')
    return curve.basis.canonical(fingerprints(FILES))


def folder(lab):
    require(lab.is_absolute() and not lab.is_relative_to(ROOT),'Private folder only')
    return lab/'夜间_20261229'/'报价开端875'


def separation(x,idx):
    def interval(name):
        d = x[name]
        return sorted([d['low'][idx],d['high'][idx]])
    a,b = interval('plan'),interval('quote')
    return max(a[0]-b[1],b[0]-a[1])>1.e-12 and not x['quote']['member']


def screen(lab):
    ref = read(case.rows.PUBLIC)
    case.rows.verify(ref)
    a,b = [read(lab/'rows778'/f'details{ed}.json') for ed in 'AB']
    require(a==b and case.rows.canonical(a)==ref['private_sha'],'Old full projection segments')
    for j,d in enumerate(NEW):
        design,y = a['rows'][d],a['timing'][d]
        require(separation(design,j) and y['opening_at_root']==('early','late')[j]
                and not y['prior_after_root'] and y['target_at_prior_quote']!='early',
                'Disjoint projections before changing retrospective conditioning')
    return ref['private_sha']


def audit(t,x,v,key):
    s = case.case.original.screen
    results = []
    snapshots = []
    with case.case.original.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
        for z in (key['sign'],key['sign']-1):
            t.s = case.case.original.model.opening(t.m,s.old.root(t,key['cover'],z,key['ratio'],key['delta']))
            xx = s.arrival.b.states(t,v)
            if z==key['sign']:
                for u,w in zip(xx,x,strict=True):
                    curve.near(u,w,'Restored quote-only states',1.e-10)
            j = key['layer']
            layer = book.audit(t,xx,v,j)
            y = curve.observe(t,xx,v,j)
            curve.near(layer['repricing'],y[:,-2:],'Direct book and normalized pricing',1.e-10)
            require(y.shape==(8**j,10),'Same observables, parent to exit')
            snapshots.append(y)
            results.append(layer)
    curve.near(*snapshots,'Paired collateral ABI',1.e-10)
    require(results[0]['supported']==results[1]['supported'],'Collateral audit agrees')
    return dict(support=all(z['passed'] for z in results),books=results,values=snapshots[0].tolist())


def verify_checks(report):
    if not report['passed']:
        return False
    checks = report['checks']
    return (len(checks)==2 and all(x['branches']==9360 and x['fraction']==1 and x['passed']
                                and 0<=x['limit']<=TOL and not x['failed'] and not x['bad'] for x in checks))


def one(lab,d,k,code):
    home = folder(lab)
    require(type(k) is int and k in range(8) and d in OLD+NEW,'One registered case')
    skip = d in OLD
    path = home/'audit'/d/f'{k}.json'
    if path.exists():
        record = read(path)
        require(record['code']==code and (d,k)==(record['date'],record['lane']),'Resume only exact receipt')
        return record
    pre = screen(lab)
    if not skip:
        initial = read(home/'audit'/ARCHIVE[0]/'0.json')
        require(initial['code']==code and initial['numerical'] and initial['check']['support'],
                'Both signs and financial gates on first archived tree')
        if (d,k)!=PILOT:
            trial = read(home/'audit'/PILOT[0]/'0.json')
            require(trial['code']==code and trial['numerical'],'First new numerical case required')
        case.run(lab,d,k,home,code)
        case.verify(lab,d,k,home,code)
    blocks = []
    # First replay of #780 uses its frozen control. The diagnostic check on each
    # new tree is repeated on B after the independent economic verification.
    for ed in 'AB':
        args = () if skip else (home,code)
        t,x,v,key,review = case.load(lab,d,k,ed,*args)
        passed = verify_checks(review)
        require(passed==review['passed'],'No silent omission on a failure')
        check = audit(t,x,v,key) if passed else None
        blocks.append(dict(code=code,date=d,lane=k,projection=pre,review=review,numerical=passed,check=check))
    require(blocks[0]==blocks[1] and signature()==code,'Same checks on A and B')
    save(path,blocks[0])
    return blocks[0]


def sealed(lab,d,k,code):
    root = folder(lab)
    file = root/'audit'/d/f'{k}.json'
    row = read(file)
    base = ((lab/'quote780') if d in OLD else root)/d/f'pair{k}'
    trial = read(base/'trial.json')
    require((row['date'],row['lane'],row['code'])==(d,k,code) and row['review']==read(base/'verify.json')
            and row['review']['trial']==digest(base/'trial.json') and
            row['numerical']==verify_checks(row['review']),'Prior attempt and paired verification')
    if 'sha' in trial:
        require(trial['sha']==digest(base/'tree.npz'),'Control fingerprint')
    return row,digest(file)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda a:Path(a).resolve(),required=True)
    p.add_argument('--day',choices=NEW+OLD,required=True)
    p.add_argument('--lane',choices=range(8),type=int,required=True)
    a = p.parse_args()
    record = one(a.lab,a.day,a.lane,signature())
    sealed(a.lab,a.day,a.lane,record['code'])
    print(record['date'],record['lane'],record['numerical'],bool(record['check'] and record['check']['support']))
