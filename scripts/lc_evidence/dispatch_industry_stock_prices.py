"""#843. Do inventories and their location help price comparisons across blocks?"""
import argparse
from pathlib import Path
import numpy as np

from . import (dispatch_industry_stock_balance as balance,dispatch_industry_finance as finance)
from .record import ROOT,VERIFY,digest,read,require,fingerprints,months

REG = ROOT/'references/lc_evidence_dispatch_industry_stock_prices_20261229.json'
PUBLIC = VERIFY/REG.name
basis = balance.basis
FILES = list(dict.fromkeys([*balance.FILES,*balance.PUBLIC,*finance.FILES,finance.PUBLIC,*basis.FILES,
                            *basis.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_stock_prices.py']))
XCOL = dict(mean=(),market=(0,),net=(0,1),location=(0,2),both=(0,1,2),factory=(0,3))
METHODS = ('zero',*XCOL)
BLOCKS = dict(spot=((17,36),(36,50)),recent=((16,30),),
              close=((12,24),(24,36)),settle=((12,24),(24,36)))
VERSIONS = balance.history.VERSIONS
EPS = 1.e-12


def signature():
    require(read(REG)['id']==843,'Separate price histories')
    return basis.canonical(fingerprints(FILES))


def offset(month,n):
    y,m = divmod(int(month[:4])*12+int(month[-2:])-1+n,12)
    return f'{y:04d}-{m+1:02d}'


def indicators(stock,origin,cut):
    start,end = [stock[offset(origin,i)] for i in (-3,-2)]
    R,C = (start[k] for k in ('refinery_t','downstream_t'))
    r,c = (end[k] for k in ('refinery_t','downstream_t'))
    signal = [np.log((r+c)/(R+C)),np.log((r/c)/(R/C)),np.log(r/R)]
    def available(strict):
        def prior(row):
            return {p['sha256'] for p in row['prints'] if p['cover']<cut and
                    (not strict or p['catalogue_or_path_date']<cut)}
        left,right = prior(start),prior(end)
        return bool(left and right),bool(left & right)
    return signal,dict(zip(('cover','cover_pair','dated','dated_pair'),
                           (*available(False),*available(True)),strict=True))


def panel(a,b,stock):
    dates = list(a['month'])
    logp = np.log(a['p']/a['cpi'])
    rows = {}
    for i,d in enumerate(dates):
        if d<'2021-08':
            continue
        x,clock = indicators(stock,d,d+'-01')
        rows[d] = dict(m=logp[i-1]-logp[i-2],x=x,y=logp[i]-logp[i-1],clock=clock)
    out = dict(spot=rows,recent={d:r for d,r in rows.items() if d>='2023-04'})
    require(list(out['spot'])==list(months('2021-08','2025-09')) and
            list(out['recent'])==list(months('2023-04','2025-09')),'Stock-spot window')
    for mark in ('close','settle'):
        rows = {}
        for row,level in zip(b['records']['10'][mark],b['levels']['10'][:-1],strict=True):
            m,t = row['origin'],row['target']
            require(not row['omitted'] and m==level['month']==level['day'][:7] and t==offset(m,1),
                    'Actual next-month code from signed strip')
            x,clock = indicators(stock,m,level['day'])
            rows[t] = dict(m=row['c'],x=x,y=row['u'],clock=clock)
        require(list(rows)==list(months('2024-01','2026-12')),'All contracts')
        out[mark] = rows
    return out


def fit(rows,first):
    values = list(rows.values())
    y = np.asarray([v['y'] for v in values])
    x = np.array([[v['m'],*v['x']] for v in values])
    require(np.isfinite(x).all() and np.isfinite(y).all() and x.shape==(len(y),4),'No missing row')
    out = {}
    for t,d in enumerate(rows):
        if t<first:
            continue
        prediction,params = dict(zero=0.),{}
        for key,columns in XCOL.items():
            W = np.column_stack([np.ones(len(y)),x[:,list(columns)]])
            data = W[:t]
            beta,_,rank,_ = np.linalg.lstsq(data,y[:t],rcond=None)
            require(rank==len(columns)+1 and max(abs(data.T@(data@beta-y[:t])))<1.e-9,
                    'Training rows only and full numerical rank')
            prediction[key] = float(W[t]@beta)
            params[key] = beta.tolist()
        out[d] = dict(training=t,prediction=prediction,coefficients=params)
    return out


def metrics(loss):
    return np.array([np.mean(np.abs(loss)),np.sqrt(np.mean(loss**2))])


def score(rows,pred,lo,hi):
    ds = list(rows)[lo:hi]
    y = np.array([rows[d]['y'] for d in ds])
    residual = {name:y-np.array([pred[d]['prediction'][name] for d in ds]) for name in METHODS}
    n = len(ds)
    report = dict(n=n,first=ds[0],last=ds[-1],
                  timing={k:sum(int(rows[d]['clock'][k]) for d in ds) for k in rows[ds[0]]['clock']},
                  losses={k:dict(zip(('mae','rmse'),metrics(v).tolist(),strict=True)) for k,v in residual.items()})
    compare = {}
    for name in METHODS:
        if name=='both':
            continue
        x,z = residual['both'],residual[name]
        difference = metrics(x)-metrics(z)
        deleted = np.array([metrics(np.delete(x,i))-metrics(np.delete(z,i)) for i in range(n)])
        compare[name] = dict(difference=difference.tolist(),min=deleted.min(0).tolist(),
                             max=deleted.max(0).tolist(),deleted_wins=(deleted< -EPS).sum(0).tolist(),
                             robust=bool((difference< -EPS).all() and (deleted< -EPS).all()))
    report.update(comparisons=compare,dominates=all(c['robust'] for c in compare.values()))
    return report


def compute(lab):
    h = basis.folder(lab)
    code = signature()
    balance.verify(list(map(read,balance.PUBLIC)))
    finance.verify(read(finance.PUBLIC))
    packets = []
    for ed in 'AB':
        a,_,src = basis.levels(lab,ed)
        require(src['inputs']==read(basis.PUBLIC[0])['inputs'],'Original monthly levels')
        path = h/f'finance{ed}.json'
        history = h/f'history{ed}.json'
        require(digest(path)==read(finance.PUBLIC)['private'] and
                digest(history)==read(balance.PUBLIC[0])['private'],'Actual contracts and two-ring inventory')
        b,stocks = read(path),read(history)['series']
        raw,result = {},{}
        for ver in VERSIONS:
            data = panel(a,b,stocks[ver])
            raw[ver],result[ver] = {},{}
            for k,blocks in BLOCKS.items():
                rows = data[k]
                forecast = fit(rows,blocks[0][0])
                raw[ver][k] = dict(inputs=rows,history=forecast)
                result[ver][k] = [score(rows,forecast,*span) for span in blocks]
        file = h/f'pricing{ed}.json'
        basis.seal(file,raw)
        body = dict(id=843,code=code,private=digest(file),results=result)
        basis.seal(h/f'pricing_summary{ed}.json',body)
        packets.append(body)
    require(packets[0]==packets[1] and signature()==code,'Replayed both histories')
    return packets[0]


def verify(d):
    require(d['id']==843 and d['code']==signature() and len(bytes.fromhex(d['private']))==32,'Two-ring pricing')
    out = {}
    for name in VERSIONS:
        for k,blocks in BLOCKS.items():
            table = d['results'][name][k]
            require(len(table)==len(blocks),'All blocks')
            for i,(lo,hi) in enumerate(blocks):
                v = table[i]
                require(v['n']==hi-lo and set(v['losses'])==set(METHODS) and
                        set(v['comparisons'])==set(METHODS)-{'both'},'All comparators')
                require(all(x['mae']<=x['rmse']+EPS for x in v['losses'].values()),'Loss ordering')
                c = v['timing']
                require(0<=c['dated_pair']<=c['dated']<=c['cover']<=hi-lo and
                        c['dated_pair']<=c['cover_pair']<=c['cover'],'Evidence not vintage imputation')
                for method,r in v['comparisons'].items():
                    delta = [v['losses']['both'][x]-v['losses'][method][x] for x in ('mae','rmse')]
                    require(np.allclose(delta,r['difference'],atol=EPS,rtol=0.) and
                            r['robust']==(max(delta+r['max'])< -EPS),'Each block and deletion')
                require(v['dominates']==all(r['robust'] for r in v['comparisons'].values()),'Decision')
            out[name+'_'+k] = all(v['dominates'] for v in table)
    a,b = [d['results'][v] for v in VERSIONS]
    require(a['close']==b['close'] and a['settle']==b['settle'],'No August 2023 change enters futures')
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Signed levels required')
    body = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(body))
    if a.publish:
        basis.seal(PUBLIC,body)
