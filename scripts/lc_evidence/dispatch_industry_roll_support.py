"""#877. Cumulated two-month spot path and constant delivery repricing."""
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np

from . import (dispatch_industry_roll_ledgers as old, dispatch_industry_witness as witness,
               dispatch_industry_roll_bound as bound)
from .record import ROOT, VERIFY, read, require, digest, fingerprints

PUBLIC = VERIFY/old.REG.name
FILES = list(dict.fromkeys([*old.FILES,*witness.FILES,*bound.FILES,
                            ROOT/'tests/test_lc_dispatch_industry_roll_bound.py',
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_industry_roll_support.py']))
spot = old.spot
MARKS = spot.MARKS
TESTS = ('basis','move','joint')


def signature():
    return spot.c.issue.basis.canonical(fingerprints(FILES))


def ledger(lab,edition):
    code = old.signature()
    rows = {}
    checks = []
    seals = []
    for i in range(8):
        file = old.home(lab)/f'{edition}{i}.json'
        src = read(file)
        require(src['signature']==code and src['lane']==i and tuple(src['ledgers'])==old.anchor.DAYS,
                'Signed original calendar')
        seals.append(digest(file))
        for d,q in src['ledgers'].items():
            require(q['passed'] and all(q['opening_eligible']) and np.all(q['supported']),
                    'Interior open and second near eligibility required throughout')
            rows[d,i] = q
            checks.extend(q['checks']['signs'].values())
    peak = max(u['error']['next_quote'] for u in checks)
    require(len(checks)==320 and sum(z['next_count'] for z in checks)==27648 and peak<=1.e-8,
            'All adjacent addresses and collateral signs')
    return rows,dict(lanes=seals,peak=peak,
                     room=min(min(u['opening_room'],u['next_room']) for u in checks),
                     slack=min(min(u['opening_slack'],u['next_slack']) for u in checks))


def filtered(rows):
    return {k:any(q[k] for q in rows) for k in TESTS}


def summary(rows):
    def sample(data):
        base = [z['outer'] for z in data]
        points = [p for z in data for p in z['fixed']]
        selection = [filtered(z['fixed']) for z in data if z['fixed']]
        def flags(items):
            return dict(n=len(items),**{k:sum(int(p[k]) for p in items) for k in TESTS})
        return dict(outer=flags(base),witness=flags(selection),points=flags(points),
                    necessary=min(z['lower'] for z in base),
                    upper_missing=sum(z['upper'] is None for z in base))
    grouped = defaultdict(list)
    for q in rows:
        grouped[q['day']].append(q)
    monthly = {day:sample(data) for day,data in grouped.items()}
    out = sample(rows)
    for k in ('outer','witness','points'):
        out[k]['windows'] = sum(u[k]['n']>0 for u in monthly.values())
        out[k]['survive'] = sum(u[k]['joint']>0 for u in monthly.values())
    out['max_window_lower'] = max(u['necessary'] for u in monthly.values())
    return out,monthly


def evaluate(u,t,actual):
    arguments = (u['p0'],u['truth'][:,0],actual[3],actual[4],u['F2'],u['mass'][:,2],t)
    base = bound.bounds(*arguments)
    frozen = [bound.bounds(*arguments,p2=y[24+t]) for y in u['ys']]
    require(base['spot_ok'] and all(z['spot_ok'] for z in frozen),'Retain all signed physical candidates')
    for z in [base,*frozen]:
        require((not z['joint'] or (z['basis'] and z['move'])) and
                (z['upper'] is None or z['upper']>=z['lower']>=0.),'Shared realization')
    require(all(not z[k] or base[k] for k in TESTS for z in frozen),'A point implies an address')
    return dict(outer=base,fixed=frozen)


def compute(lab,edition):
    code = signature()
    events = witness.load(lab,edition)
    anchors,rec = ledger(lab,edition)
    src = lab/'夜间_20261229'/'同码现货'/f'rows{edition}.json'
    require(digest(src)==read(spot.PUBLIC)['private'],'Original markets')
    obs = read(src)
    detail = {k:[] for k in MARKS}
    for (d,i,s,t),u in events.items():
        j,l,pair = u['lag'],u['parent'],u['pair']
        q = anchors[d,pair]
        require(q['j']==j and i==pair*8**(j-1)+l,'Exact D address')
        k = 8*l+s
        for a,b in [('weights','w'),('F2','F2'),('P1','p1'),('F1','F1')]:
            spot.c._same(q[a][k],u[b],'Same '+a)
        spot.c._same(q['H1'][k],float(u['w']@u['F2']),'Next quote weighted with the correct kernel')
        day = spot.c.strip_shift(d)
        for r,label in enumerate((d,day)):
            spot.c._same(u['truth'][r],obs[label]['actual']['close'][:4],'Adjacent observations only')
        for mark in MARKS:
            answer = evaluate(u,t,obs[day]['actual'][mark])
            detail[mark].append(dict(day=d,i=i,s=s,t=t,build=bool(u['truth'][0,2]>1.e-10),**answer))
    output = {}
    for m,z in detail.items():
        output[m] = {}
        for group,rows in [('all',z),('build',[v for v in z if v['build']])]:
            output[m][group],_ = summary(rows)
    path = old.home(lab)/f'bounds{edition}.json'
    old.save(path,detail)
    require(code==signature(),'No code drift')
    return dict(id=877,code=code,details=digest(path),ledgers=rec,results=output)


def verify(body):
    z = body['ledgers']
    require(body['id']==877 and body['code']==signature() and len(bytes.fromhex(body['details']))==32
            and len(set(z['lanes']))==8 and z['peak']<=1.e-8 and z['room']>1.e-8 and z['slack']>0,
            'Conditional valuation and receipts')
    for m in MARKS:
        for k,totals in [('all',(3803,2160,3832)),('build',(1656,676,None))]:
            table = body['results'][m][k]
            for name,n in zip(('outer','witness','points'),totals,strict=True):
                h = table[name]
                require((n is None or h['n']==n) and 0<=h['survive']<=h['windows']<=20 and
                        0<=h['joint']<=min(h['basis'],h['move'])<=max(h['basis'],h['move'])<=h['n'],
                        'Complete nested historical populations')
            require(table['outer']['joint']>=table['witness']['joint'] and
                    table['points']['joint']>=table['witness']['joint'],'Same-point comparisons')
    return {m:body['results'][m]['all'] for m in MARKS}


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda z:Path(z).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require((a.lab is None)==(a.edition is None) and (not a.publish or a.edition=='B'),'A and B')
    if a.lab:
        r = compute(a.lab,a.edition)
        print(verify(r))
        old.save(old.home(a.lab)/f'report{a.edition}.json',r)
        if a.edition=='B':
            require(r==read(old.home(a.lab)/'reportA.json'),'Exact A and B')
            if a.publish:
                old.save(PUBLIC,r)
    else:
        print(verify(read(PUBLIC)))
