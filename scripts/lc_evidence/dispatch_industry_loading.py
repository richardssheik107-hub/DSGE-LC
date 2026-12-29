"""#839. Compare within-branch relative changes, preserving common observations."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_industry_production as original,dispatch_industry_scale as scale,
               dispatch_industry_stock_balance as rings)
from .record import ROOT, VERIFY, digest, read, require, fingerprints, months

basis = scale.basis
REG = ROOT/'references/lc_evidence_dispatch_industry_loading_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*original.FILES,*scale.FILES,scale.PUBLIC,*rings.support.FILES,rings.support.PUBLIC,
                            Path(rings.__file__).resolve(),REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_loading.py']))
EPS = 1.e-8
MAPS = ('load','active','installed')
GROUPS = ('all','hit','between','outside')


def signature():
    require(read(REG)['id']==839 and original.ROUTES==scale.NAMES and tuple(original.FIELDS[1:])==MAPS,
            'Production and measurement order')
    return basis.canonical(fingerprints(FILES))


def growth(box,w):
    a = np.asarray(box)
    require(a.shape==(2,3) and np.isfinite(a).all() and np.min(a)>w>=0.,'Positive raw endpoints')
    return np.log((a[1]-w)/(a[0]+w)), np.log((a[1]+w)/(a[0]-w))


def compare(g,lo,hi):
    """Minimal uniform log-growth adjustment AFTER eliminating a common shift.

    A three-route rank hit requires all strict empirical orders. Empty orders
    do not count. No probability is inferred by pooling unequal monthly trees.
    """
    require(g.ndim==2 and g.shape[1]==3 and lo.shape==hi.shape==(3,) and
            np.isfinite(g).all() and (lo<=hi).all(),'Common route triplet')
    err = np.maximum(0.,.5*((lo-g).max(1)-(hi-g).min(1)))
    greater = lo[:,None]>hi[None,:]
    pred = g[:,:,None]>g[:,None,:]+1.e-12
    rank = (pred | ~greater).all((1,2)) & greater.any()
    return err,int(greater.sum()),rank


def diagnostic(p,q,u,w):
    qlo,qhi = growth(q,w)
    ulo,uhi = growth(u,.5 if w else 0.)
    def calc(key):
        a = p[key]
        require((a>0).all(),'Positive line observations')
        return np.log(a[:,1]/a[:,0])
    g = calc('q')
    eq,tq,rq = compare(g,qlo,qhi)
    raw = dict(q=eq.tolist(),order_q=rq.tolist(),q_constraints=tq)
    for k in MAPS:
        d = calc(k)
        eu,tu,ru = compare(d,ulo,uhi)
        eb,tb,rb = compare(g-d,qlo-uhi,qhi-ulo)
        # B=Q/U is derived. Matching U and B simultaneously at the same
        # endpoints is exactly matching Q and U; independent B boxes overcount.
        both = (eq<=EPS)&(eu<=EPS)
        require((eb[both]<=2*EPS).all(),'Joint projection must fit marginal B')
        raw[k] = dict(u=eu.tolist(),b=eb.tolist(),order_u=ru.tolist(),order_b=rb.tolist(),
                      u_constraints=tu,b_constraints=tb)
    return raw


def _series(row):
    q = np.asarray(row['q'])<=EPS
    data = dict(q=q,rank_q=np.array(row['order_q']))
    for k in MAPS:
        r = row[k]
        u,b = np.array(r['u'])<=EPS,np.array(r['b'])<=EPS
        data.update({k+'_u':u,k+'_b':b,k+'_joint':u&q,k+'_inconsistent':(u&b)&~q,
                     k+'_rank_u':np.array(r['order_u']),k+'_rank_b':np.array(r['order_b']),
                     k+'_rank_joint':np.array(r['order_u'])&data['rank_q']})
    return data


def summarize(rows):
    vectors = list(map(_series,rows))
    detail = dict(months=len(rows),addresses=sum(len(v['q']) for v in vectors),
                  min_q=float(min(min(r['q']) for r in rows)),
                  median_month_min_q=float(np.median([min(r['q']) for r in rows])))
    for k in vectors[0]:
        col = [v[k] for v in vectors]
        detail[k] = dict(months=sum(bool(x.any()) for x in col),addresses=sum(int(x.sum()) for x in col),
                         equal_month_fraction=float(np.mean([x.mean() for x in col])))
    detail['informative'] = dict(q=sum(bool(r['q_constraints']) for r in rows),
                                 u=sum(bool(r['load']['u_constraints']) for r in rows),
                                 b=sum(bool(r['load']['b_constraints']) for r in rows),
                                 qu=sum(bool(r['q_constraints'] and r['load']['u_constraints']) for r in rows))
    for k in MAPS:
        extra = []
        for row in rows:
            u = np.array(row[k]['u'])<=EPS
            if u.any():
                q = np.array(row['q'])
                extra.append(float(q[u].min()-q.min()))
        detail[k+'_given_u'] = dict(no_eligible=len(rows)-len(extra),extra_needed=sum(v>EPS for v in extra),
                                     max_extra=max(extra) if extra else None)
    return detail


def compute(lab):
    code = signature()
    home = basis.folder(lab)
    tables,s = scale.tables.load(lab)
    require(s==read(scale.PUBLIC)['source'],'Unchanged original print')
    p = tables['single29']
    dates = tuple(months('2024-03','2026-07'))
    require(tuple(p['month'])==dates and set(original.DAYS)<set(dates),'Continuous observed endpoints')
    groups = rings.frozen(lab,'A')
    require(groups==rings.frozen(lab,'B'),'Frozen support')
    locked = dict(all=list(groups),hit=[m for m,g in groups.items() if g=='hit'],
                  between=[m for m,g in groups.items() if g=='between'],
                  outside=[m for m,g in groups.items() if g in ('high','low')])
    summaries = []
    a,b = [original.extract(lab,t) for t in 'AB']
    original.verify_pair(a,b)
    for ed,(panel,proof) in zip('AB',[a,b],strict=True):
        private,brief = {},{}
        for label,w in scale.WIDTHS.items():
            records = {}
            for m in original.DAYS:
                i = dates.index(m)
                records[m] = diagnostic(panel[m],p['q'][i-1:i+1],p['rate'][i-1:i+1],w)
            brief[label] = {k:summarize([records[d] for d in v]) for k,v in locked.items()}
            private[label] = records
        file = home/f'loading{ed}.json'
        basis.seal(file,private)
        summaries.append(dict(id=839,code=code,private=digest(file),reference=proof,results=brief))
        basis.seal(home/f'loading_summary{ed}.json',summaries[-1])
    require(summaries[0]==summaries[1] and code==signature(),'Both signed input sets')
    return summaries[0]


def verify(z):
    require(z['id']==839 and z['code']==signature() and len(bytes.fromhex(z['private']))==32 and
            z['reference']['addresses_count']==1856,'Production proof')
    p = z['results']
    for k in scale.WIDTHS:
        v = p[k]
        require(tuple(v[g]['months'] for g in GROUPS)==(22,7,7,8) and v['all']['addresses']==1856
                and sum(v[h]['addresses'] for h in GROUPS[1:])==1856,'All support groups')
        for g in GROUPS:
            d = v[g]
            for key in MAPS:
                require(d[key+'_joint']['months']<=min(d['q']['months'],d[key+'_u']['months']) and
                        d[key+'_given_u']['no_eligible']+d[key+'_u']['months']==d['months']
                        and d[key+'_rank_joint']['months']<=d['informative']['qu'],'Same address')
            for measure in ['q',*(m+'_'+h for m in MAPS for h in ('u','b','joint'))]:
                require(p['point'][g][measure]['addresses']<=d[measure]['addresses']<=
                        p['wide'][g][measure]['addresses'],'Expanded boxes')
    return {k:p['printed']['all'][k] for k in ('q','rank_q','load_u','active_u','installed_u',
                                               'load_rank_joint','active_rank_joint','installed_rank_joint')}


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Signed original archives')
    data = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(data))
    if a.publish:
        basis.seal(PUBLIC,data)
