"""#881. Lower bound on how many arbitrary level errors could repair dispersion."""
import argparse
from itertools import combinations
from math import comb, sqrt
from pathlib import Path

import numpy as np

from . import dispatch_industry_level_error as levels
from .record import ROOT, VERIFY, digest, read, require, fingerprints

prior = levels.prior
source = prior.source
stock = source.stock
REG = ROOT/'references/lc_evidence_dispatch_industry_stock_scale_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*levels.FILES,levels.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_stock_scale.py']))
PAD = 1.e-10
SLACK = .01


def signature():
    require(read(REG)['id']==881 and prior.source.c.BAND==SLACK,'Frozen stock dispersion audit')
    return levels.basis.canonical(fingerprints(FILES))


def spans(values,k):
    """Unchanged endpoint pairs fix the sum of changes between them.

    Minimize sum of squared differences to a common scalar. On an intact
    span of length L, the minimum is L*(span_mean-scalar)^2. Outside the
    first and last retained readings changes are free. Each output row
    is (total length, sum of changes, sum of L*span_mean^2, bit mask).
    """
    n = len(values)+1
    require(0<=k<=n<=20 and np.isfinite(values).all(),'One calendar block')
    prefix = np.r_[0.,np.cumsum(values)]
    ids = np.array(list(combinations(range(n),n-k)),int)
    bits = (1<<ids).sum(1)
    gaps = np.diff(ids,axis=1)
    flows = np.diff(prefix[ids],axis=1)
    return np.column_stack([gaps.sum(1),flows.sum(1),(flows**2/gaps).sum(1),bits])


def combine(a,b):
    length,s,q = [v[:,None]+w for v,w in zip(a.T[:3],b.T[:3],strict=True)]
    return q-s*s/np.maximum(length,1.)


def check(y,incidence,mask):
    # Separate regression on a constant and the selected incidence columns.
    ids = [j for j in range(incidence.shape[1]) if (mask>>j)&1==0]
    mat = np.column_stack([np.ones(len(y)),incidence[:,ids]])
    beta = np.linalg.lstsq(mat,y,rcond=None)[0]
    return float(np.mean((y-mat@beta)**2))


def inverse(y,cut,incidence,upper):
    require(np.isfinite(y).all() and len(y)>cut>0 and
            incidence.shape==(len(y),len(y)+2),'Two connected components')
    n1,n2 = cut+1,len(y)-cut+1
    require(not incidence[:cut,n1:].any() and not incidence[cut:,:n1].any(),'No bridge')
    cache = {}
    def rows(part,k):
        if (part,k) not in cache:
            data = y[:cut] if part==0 else y[cut:]
            cache[part,k] = spans(data,k)
        return cache[part,k]
    minima = []
    checked = []
    for k in range(n1+n2+1):
        minimum = np.inf
        visited = 0
        for i in range(max(0,k-n2),min(n1,k)+1):
            a,b = rows(0,i),rows(1,k-i)
            for first in range(0,len(a),16):
                sub = a[first:first+16]
                matrix = combine(sub,b)
                visited += matrix.size
                idx = int(np.argmin(matrix))
                if matrix.flat[idx]<minimum:
                    minimum = float(matrix.flat[idx])
                    l,r = divmod(idx,len(b))
                    mask = int(sub[l,3]) | int(b[r,3])<<n1
        require(visited==comb(n1+n2,k) and mask.bit_count()==n1+n2-k,'All patterns')
        value = minimum/len(y)
        require(abs(value-check(y,incidence,mask))<1.e-12 and value>=-1.e-12,
                'Least-squares reconstruction')
        sd = sqrt(max(value,0.))
        require(not minima or sd<=minima[-1]+1.e-8,'Nested sets')
        minima.append(sd)
        checked.append(visited)
        if sd<=upper+PAD:
            break
    require(minima[-1]<=upper+PAD,'Reach a nonexcluded pattern')
    return dict(minimum=minima,patterns=checked,first_unresolved=k,
                with_slack=next(i for i,x in enumerate(minima) if x<=upper+SLACK+PAD))


def bound(blocks,dates):
    require(len(blocks)==len(dates)>=2 and all(np.isfinite(u).all() for u in blocks),
            'Complete calendar')
    center = float(np.mean([u.mean() for u in blocks]))
    sq = [(u-center)**2 for u in blocks]
    total,idx = source.reach.calendar_max(sq,dates,8)
    raw,_ = source.reach.calendar_max([u**2 for u in blocks],dates,8)
    path = [u[k] for u,k in zip(blocks,idx,strict=True)]
    v = float(np.std(path))
    ub = float(np.sqrt(total/len(blocks)))+PAD
    free = float(np.sqrt(np.mean([u.max() for u in sq])))+PAD
    zero = float(np.sqrt(raw/len(blocks)))+PAD
    require(v<=min(ub,zero) and ub<=free+PAD,'Feasible, centered and independent cases')
    return dict(witness=v,upper=ub,free=free,zero=zero)


def load(lab,edition):
    market,model = prior.inputs(lab,edition)
    history = stock.basis.folder(lab)/f'history{edition}.json'
    require(digest(history)==read(stock.PUBLIC[0])['private'],'#837 stock history')
    record = read(history)
    out = []
    for version in stock.history.VERSIONS:
        links = {v['right']:v for v in record['pairs'][version]}
        z = record['series'][version]
        rows = []
        for d in prior.DATES:
            left = links[d]['left']
            require(source.c.strip_shift(left)==d,'True calendar predecessor')
            x,y = (float(z[k]['refinery_t']) for k in (d,left))
            require(x>0 and y>0,'Positive reported stocks')
            rows.append([market[d][3],np.log(x)-np.log(y),bool(links[d]['same_print'])])
        out.append(rows)
    require(len(out)==2 and out[0]==out[1],'All archive versions agree in this window')
    return np.array(out[0]),[model[d][:,2] for d in prior.DATES]


def compute(lab,edition):
    code = signature()
    days = prior.DATES
    lv,inc = levels.incidence(days)
    require(len(lv)==24 and days[7:9]==('2025-03','2025-05') and days[-9]=='2025-10',
            'Original 22 retained changes')
    a,z = load(lab,edition)
    result = {}
    for name,ids in [('full',np.arange(22)),('same',np.flatnonzero(a[:,2])),('late',np.arange(13,22))]:
        q = bound([z[i] for i in ids],[source.c._calendar_date(days[i]) for i in ids])
        series = {}
        for j,key in enumerate(('plant','refinery')):
            v = a[ids,j]
            item = dict(sd=float(v.std()),above=bool(v.std()>q['upper']+SLACK))
            if name=='full':
                item['inverse'] = inverse(v,8,inc,q['upper'])
            series[key] = item
        result[name] = dict(n=len(ids),model=q,series=series)
    require(code==signature(),'Code stability')
    return dict(id=881,code=code,windows=result)


def verify(body):
    require(body['id']==881 and body['code']==signature(),'Receipt and source')
    for tag,n in [('full',22),('same',16),('late',9)]:
        z = body['windows'][tag]
        m = z['model']
        require(z['n']==n and 0<=m['witness']<=m['upper']<=m['free']+PAD,'SD envelope')
        for key in ('plant','refinery'):
            r = z['series'][key]
            require(r['sd']>=0 and r['above']==(r['sd']>m['upper']+SLACK),'SD comparison')
            if tag=='full':
                w = r['inverse']
                k = w['first_unresolved']
                v = w['minimum']
                require(0<=w['with_slack']<=k and len(v)==k+1 and
                        w['patterns']==[comb(24,i) for i in range(k+1)] and abs(v[0]-r['sd'])<PAD
                        and sum(x>m['upper']+PAD for x in v)==k and
                        sum(x>m['upper']+PAD+SLACK for x in v)==w['with_slack']
                        and np.max(np.diff(v),initial=0.)<1.e-8,'Level incidence minima')
    return body['windows']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda z:Path(z).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab is not None or not a.publish,'Never republish by loading a receipt')
    if a.lab:
        result = compute(a.lab,'A')
        require(result==compute(a.lab,'B'),'Matched archive editions')
        print(verify(result))
        if a.publish:
            levels.basis.seal(PUBLIC,result)
    else:
        print(verify(read(PUBLIC)))
