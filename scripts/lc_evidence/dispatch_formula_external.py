"""External purchase-price mix and the same addresses under a fixed recipe."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_formula_check as a, dispatch_formula_quotes as market
from .record import ROOT, VERIFY, read, digest, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_formula_external_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*a.FILES,*market.FILES,a.w.PUBLIC,a.b.PUBLIC,market.PUBLIC,REG,
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_formula_external.py']))
SOURCES = ('d10','monthly')


def signature():
    a.verify(read(a.w.PUBLIC))
    market.verify(read(market.PUBLIC))
    r = read(REG)
    require(r['id']==943 and tuple(r['months'])==a.ref.NEW and read(a.w.PUBLIC)['comparison']['complete'],
            'Both first pairs at the audited boundary')
    return a.gate.marks.canonical(fingerprints(FILES))


def intervals(gross,ratio,lo,hi,width):
    require(np.shape(gross)==(8,) and 0<lo<=hi and np.isfinite([ratio,lo,hi,width]).all()
            and ratio>0 and min(gross)>0 and np.isfinite(gross).all() and 0<=width<=.01,
            'Eight positive values in consistent units')
    center = np.log(gross/ratio)
    left = np.maximum(center-width,np.log(lo))
    right = np.minimum(center+width,np.log(hi))
    return left,right


def simultaneous(first,second):
    return int((np.maximum(first[0][:,None],second[0])<=np.minimum(first[1][:,None],second[1])).sum())


def errors(x,truth):
    z = x[:,[0,1,2,3,8,9]]
    hits = (abs(z-truth)<=.01)
    signs = np.sign(z[:,:4])==np.sign(truth[:4])
    return ((hits[:,:4]&signs).all(1),hits[:,[1,2,4,5]].all(1)&signs[:,1:3].all(1))


def single(x,quotes,y,lo,hi):
    rate = x[:,16]
    left,right = intervals(rate,quotes,lo,hi,.01)
    exact = (rate>=lo*quotes)&(rate<=hi*quotes)
    distance = np.maximum(0.,np.maximum(np.log(rate/(hi*quotes)),np.log(lo*quotes/rate)))
    ok = left<=right
    out = {}
    for mark,truth in y.items():
        four,strip = errors(x,truth)
        out[mark] = dict(four=int((ok&four).sum()),stock_strip=int((ok&strip).sum()))
    return dict(exact=int(exact.sum()),band=int(ok.sum()),closest=float(np.min(distance)),
                extra_factor=float(np.exp(np.maximum(0.,np.min(distance)-.01))),
                mean_gap=float(distance.mean()),joint=out)


def review(lab):
    code = signature()
    primary = read(a.screen.anchor.PUBLIC)['anchor']
    lo,hi = primary['lower'],primary['upper']
    sources = [market.load(lab,ed) for ed in 'AB']
    require(sources[0]==sources[1],'Two signed external reads')
    targets = [a.screen.marks.archive(lab,e)[1] for e in 'AB']
    docs,paths = {},[]
    for day in a.ref.NEW:
        path = a.w.folder(lab)/day/'audit.json'
        paths.append(digest(path))
        row = read(path)
        docs[day] = {}
        for key,item in [('D',row['initial']),('recipe',row['final'])]:
            require(item['numerical'] and item['financial'],'Only complete audited endpoints')
            docs[day][key] = np.array(item['values'])
    require(a.gate.marks.canonical(paths)==read(a.w.PUBLIC)['private'],'Same two records')
    result = {}
    for key in ('D','recipe'):
        result[key] = {}
        for quote in SOURCES:
            tests = {0.:[],.01:[]}
            bydate = {}
            for day in a.ref.NEW:
                x = docs[day][key]
                price = sources[0][quote][day]
                for width,q in tests.items():
                    q.append(intervals(x[:,16],price,lo,hi,width))
                y = {}
                for mark in a.screen.marks.MARKS:
                    y[mark] = targets[0][day][mark][0]
                    a.screen.marks.same(y[mark],targets[1][day][mark][0],'Same market facts')
                bydate[day] = single(x,price,y,lo,hi)
            result[key][quote] = dict(combination=simultaneous(*tests[0.]),
                                     combination_band=simultaneous(*tests[.01]),dates=bydate)
    return dict(id=943,source=code,diagnostic=result,expand=False)


def verify(z):
    require(z['id']==943 and z['source']==signature() and not z['expand']
            and set(z['diagnostic'])=={'D','recipe'},'Supplement only')
    for row in z['diagnostic'].values():
        require(set(row)==set(SOURCES),'Both timing definitions')
        for result in row.values():
            require(set(result['dates'])==set(a.ref.NEW)
                    and 0<=result['combination']<=result['combination_band']<=64,
                    'Common intensity and each case')
            for r in result['dates'].values():
                require(0<=r['exact']<=r['band']<=8 and 0<=r['closest']<=r['mean_gap']
                        and abs(r['extra_factor']-np.exp(max(0.,r['closest']-.01)))<1.e-12
                        and set(r['joint'])==set(a.screen.marks.MARKS)
                        and all(0<=v<=r['band'] for m in r['joint'].values() for v in m.values()),
                        'Same-address joint conditions')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=lambda q:Path(q).resolve())
    parser.add_argument('--publish',action='store_true')
    opt = parser.parse_args()
    z = review(opt.lab) if opt.lab else read(PUBLIC)
    verify(z)
    if opt.publish:
        require(opt.lab and not PUBLIC.exists(),'Fresh comparison')
        a.p.seal(PUBLIC,z)
    require(z==read(PUBLIC),'Signed external measures')
    print('Verified',z['id'])
