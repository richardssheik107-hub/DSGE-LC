"""#859. Price movement within a maturity versus rolling the contract."""
from math import log
from pathlib import Path
import argparse

import numpy as np

from . import dispatch_industry_mark_clock as clock, dispatch_industry_envelope as env
from . import dispatch_v2_calendar_book as book
from .record import ROOT, VERIFY, digest, read, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_roll_news_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*env.FILES,env.PUBLIC,*book.FILES,book.PUBLIC,*clock.FILES,clock.PUBLIC,
                           REG,Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_industry_roll_news.py']))
BAND = env.BAND
EPS = 1.e-10
STRESS = ('2025-07','2025-12')
seq = env.seq
basis = env.basis


def signature():
    require(read(REG)['id']==859 and book.TOL==1.e-8 and BAND==.01,'Preserve the original tests')
    return basis.canonical(fingerprints(FILES))


def quoted(a,b,mark):
    """Nominal movement of two consecutive fixed codes and change in the curve."""
    require([v['code'] for v in a['legs'][1:]]==[v['code'] for v in b['legs'][:2]],
            'Repricing the very same contracts')
    pairs = [clock.select_quote(r,i,mark) for r,i in [(a,0),(a,1),(b,0),(a,2),(b,1)]]
    f,g,h,j,w = [x[0] for x in pairs]
    missing = [x[1] for x in pairs]
    out = dict(missing=missing)
    if g and h:
        out['news'] = log(h/g)
        if j and w:
            out['next'] = log(w/j)
            out['shape'] = log(w/h)-log(j/g)
            require(abs(out['next']-out['news']-out['shape'])<EPS,'Matched curve')
    if f and h:
        out['roll'] = log(h/f)
        if g:
            out['carry'] = log(g/f)
            require(abs(out['roll']-out['carry']-out['news'])<EPS,'Exact nominal decomposition')
    return out


def model(lab,ed):
    raw = book.ref.private(lab)/'calendar'/f'{ed}.npz'
    receipt = read(book.PUBLIC)
    require(book.verify(receipt)[0] and digest(raw)==receipt['private'],'Exact calendar book')
    with np.load(raw,allow_pickle=False) as f:
        z = f['book']
    require(book.certify(z)==receipt['layers'],'All eligible open positions')
    table = env.levels(lab,ed)
    out = {}
    for i,(d,horizon) in enumerate(seq.calendar().items()):
        if horizon<2:
            continue
        j = 2 if d=='2026-03' else 1
        sl = slice(1,9) if j==1 else slice(9,73)
        arms = z[8*i:8*i+8,:,sl,:]
        def level(name):
            v = arms[:,:,:,book.rows.BOOK.index(name)]
            seq.trace.same(v[:,0],v[:,1])
            return np.repeat(v[:,0].ravel(),8)
        q = table[d]
        step = 8**(2-j)
        near,target = q['forward'][::step,j-1:j+1].T
        seq.trace.same(near,level('F'))
        marked = level('H')
        carry,news = np.log(marked/near),np.log(target/marked)
        seq.trace.same(carry,level('log_strip'))
        seq.trace.same(carry+news,np.log(target/near))
        hullup = np.log(q['hi_price'][::step,j]/q['lo'][::step,j-1])
        hulllow = np.log(q['lo'][::step,j]/q['hi_price'][::step,j-1])
        out[d] = dict(carry=carry,news=news,roll=carry+news,
                      hull_min=float(hulllow.min()),hull_max=float(hullup.max()))
    require(len(out)==20 and sum(len(x['news']) for x in out.values())==13824,
            'Twenty consecutive starts on unmodified trajectories')
    return out


def compare(row,paths,cpi):
    if 'carry' not in row:
        return None
    target = dict(carry=row['carry'],news=row['news']-cpi,roll=row['roll']-cpi)
    errors = {k:paths[k]-x for k,x in target.items()}
    seq.trace.same(errors['roll'],errors['carry']+errors['news'])
    dist = {k:float(np.min(abs(x))) for k,x in errors.items()}
    dist['joint'] = float(np.maximum(abs(errors['carry']),abs(errors['news'])).min())
    signed = {k:float(max(0.,-x.max())-max(0.,x.min())) for k,x in errors.items()}
    gap = max(0.,target['roll']-paths['hull_max'],paths['hull_min']-target['roll'])
    return dict(distance=dist,interval=signed,hull=gap,lower=max(0.,gap-BAND)/2,
                signal={k:float(x) for k,x in target.items()})


def shape(pairs):
    ok = [p for p in pairs if 'shape' in p]
    near,far,change = [np.array([p[k] for p in ok]) for k in ('news','next','shape')]
    def rms(x):
        return float(np.sqrt(np.mean(x**2)))
    return dict(n=len(ok),same_sign=int(np.sum(near*far>0)),
                rms_first=rms(near),rms_second=rms(far),rms_shape=rms(change),
                corr=float(np.corrcoef(near,far)[0,1]))


def evaluate(raw,models,baseline,rank,mark):
    levels = raw['levels'][rank]
    prices = list(levels.values())
    pairs = {a['month']:quoted(a,b,mark) for a,b in zip(prices,prices[1:])}
    require(len(pairs)==36,'All monthly changes')
    primary = rank=='10' and mark=='close'
    rows = {}
    for d,paths in models.items():
        i = seq.source.DAYS.index(d)
        e = seq.source.DAYS[i+1]
        cpi = log(raw['cpi'][e]/raw['cpi'][d])
        item = pairs[d]
        rows[d] = {name:compare(item,paths,delta) for name,delta in [('real',cpi),('nominal',0.)]}
        if primary:
            before = baseline[d+'_2']['scores']
            now = rows[d]['real']
            require(abs(before['hull']['cost']['roll']-now['hull'])<EPS
                    and abs(before['current']['cost']['roll']-now['distance']['roll'])<EPS,
                    'Original rolling bound')
    cases = {}
    for mode in ('real','nominal'):
        used = [r[mode] for r in rows.values() if r[mode] is not None]
        hits = {k:sum(v['distance'][k]<=BAND for v in used) for k in ('news','carry','roll','joint')}
        cases[mode] = dict(n=len(used),support=hits,
                           high=sum(v['interval']['news']>BAND for v in used),
                           low=sum(v['interval']['news']< -BAND for v in used),
                           hull=sum(v['hull']<=BAND for v in used),
                           rms={k:float(np.sqrt(np.mean([v['signal'][k]**2 for v in used])))
                                for k in ('news','roll','carry')})
    return dict(pairs=pairs,data=rows),dict(full=shape(list(pairs.values())),**cases)


def stress(details):
    result = {}
    for day in STRESS:
        a = [r['data'][day]['real'] for r in details.values() if r['data'][day]['real'] is not None]
        result[day] = dict(n=len(a),hull_out=sum(x['hull']>BAND for x in a),
                           upward=sum(x['interval']['news']>BAND for x in a),
                           downward=sum(x['interval']['news']< -BAND for x in a),
                           lower=[min(x['lower'] for x in a),max(x['lower'] for x in a)],
                           same_move=sum(x['signal']['news']*x['signal']['roll']>0 for x in a),
                           larger=sum(abs(x['signal']['news'])>abs(x['signal']['carry']) for x in a))
    return result

def compute(lab):
    code = signature()
    env.verify(read(env.PUBLIC))
    clock.verify(read(clock.PUBLIC))
    receipt = []
    for ed in 'AB':
        h = env.k.private(lab)
        source = h/f'envelope{ed}.json'
        require(digest(source)==read(env.PUBLIC)['private'],'Original quote envelope')
        raw = clock.actual_forward_quotes(lab,ed)
        data = model(lab,ed)
        out,detail = {},{}
        for rank in raw['levels']:
            for mark in ('close','settle'):
                tag = rank+'_'+mark
                detail[tag],out[tag] = evaluate(raw,data,read(source),rank,mark)
        path = h/f'roll_news{ed}.json'
        basis.seal(path,detail)
        ref = dict(id=859,code=code,results=out,stress=stress(detail),private=digest(path))
        basis.seal(h/f'roll_news_summary{ed}.json',ref)
        receipt.append(ref)
    require(receipt[0]==receipt[1] and signature()==code,'Same prices and sources in two archives')
    return receipt[0]


def verify(body):
    env.verify(read(env.PUBLIC))
    clock.verify(read(clock.PUBLIC))
    a = body['results']
    require(body['id']==859 and len(bytes.fromhex(body['private']))==32 and signature()==body['code']
            and set(a)=={f'{r}_{m}' for r in range(1,11) for m in ('close','settle')},
            'All registered marks')
    for v in a.values():
        require(0<=v['full']['same_sign']<=v['full']['n']<=36,'Available same contract pairs')
        for m in ('real','nominal'):
            q = v[m]
            b = q['support']
            require(0<=b['joint']<=min(b['carry'],b['news']) and
                    max(b.values())<=q['n']<=20 and b['roll']<=q['hull']<=q['n']
                    and q['low']+q['high']+b['news']<=q['n'],'No double attribution')
    orig = read(env.PUBLIC)['results']['2']['scores']
    d = a['10_close']['real']
    require(d['n']==20 and d['support']['roll']==orig['current']['hits']['roll_band']
            and d['hull']==orig['hull']['hits']['roll_band'],'Original registered clock')
    return d,body['stress']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Private inputs for publication')
    result = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(result))
    if a.publish:
        basis.seal(PUBLIC,result)
