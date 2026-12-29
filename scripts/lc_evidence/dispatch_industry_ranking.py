"""#842. Rank probabilities on the original transition addresses, no new fit."""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
from . import dispatch_industry_loading as check
from .record import ROOT,VERIFY,read,digest,require,fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_ranking_20261229.json'
FILES = list(dict.fromkeys([*check.FILES,check.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_ranking.py']))
PUBLIC = VERIFY/REG.name
basis,scale = check.basis,check.scale
ORDER = tuple(permutations(range(3)))
UNIFORM = np.full(6,1/6)
EPS = 1.e-12


def signature():
    require(read(REG)['id']==842 and len(ORDER)==6,'Three-way rank score')
    return basis.canonical(fingerprints(FILES))


def admissible(lo,hi,eps=0.):
    """All linear extensions of strict orders implied by disjoint intervals."""
    require(lo.shape==hi.shape and lo.ndim==2 and lo.shape[1]==3 and
            (lo<=hi).all() and np.isfinite(lo+hi).all(),'Three finite intervals')
    possible = np.array([np.all(np.column_stack([lo[:,i]<=hi[:,j]+eps
                         for t,i in enumerate(p) for j in p[t+1:]]),axis=1) for p in ORDER]).T
    require(possible.any(1).all(),'At least one linear extension')
    return possible


def distribution(x):
    require(x.ndim==2 and x.shape[1]==6 and x.any(1).all(),'Six classes')
    return np.mean(x/x.sum(1,keepdims=True),axis=0)


def brier(p):
    require(p.shape==(6,) and abs(p.sum()-1.)<=EPS and min(p)>=0.,'Simplex')
    return 1.+p@p-2*p


def bounds(rows,benchmark):
    delta,own,comp = [],[],[]
    for r in rows:
        mask = np.array(r['allowed'])
        scores = [brier(np.array(r[k]))[mask] for k in ('model',benchmark)]
        for store,x in zip((delta,own,comp),(scores[0]-scores[1],*scores),strict=True):
            store.append((x.min(),x.max()))
    d = np.array(delta)
    n = len(d)
    require(n>=2,'Leave one scored date without pooling paths')
    drop = (d.sum(0)-d)/(n-1)
    return dict(n=n,ambiguous=sum(sum(r['allowed'])>1 for r in rows),
                model=np.mean(own,axis=0).tolist(),benchmark=np.mean(comp,axis=0).tolist(),
                difference=d.mean(0).tolist(),drop=[float(drop[:,0].min()),float(drop[:,1].max())],
                wins=int((d[:,1]<-EPS).sum()),losses=int((d[:,0]>EPS).sum()))


def summarize(rows,groups):
    targets = list(rows)
    result = {}
    blocks = dict(all=targets,Q1=[d for d in targets if int(d[-2:])<=3],
                  other=[d for d in targets if int(d[-2:])>3])
    for k in ('hit','between','outside'):
        blocks[k] = [d for d in targets if groups[d] in (('low','high') if k=='outside' else (k,))]
    for label,dates in blocks.items():
        result[label] = {}
        for key in ('uniform','lag','calendar'):
            use = [rows[d] for d in dates if rows[d][key] is not None]
            if len(use)>=2:
                result[label][key] = bounds(use,key)
    prob = np.array([r['model'] for r in rows.values()])
    fit = [p[np.array(r['allowed'])] for p,r in zip(prob,rows.values(),strict=True)]
    good = np.array([(x.min(),x.max()) for x in fit]).mean(0)
    concentration = float(np.mean(np.sum((prob-UNIFORM)**2,axis=1)))
    reward = 2*(good-1/6)
    np.testing.assert_allclose(concentration-reward[::-1],result['all']['uniform']['difference'],
                               rtol=0.,atol=EPS)
    result['decomposition'] = dict(concentration=concentration,mass=good.tolist(),reward=reward.tolist())
    return result


def score(panel,p,groups,w):
    dates = list(p['month'])
    rows = {}
    def order(d):
        x = check.growth(p['q'][d-1:d+1],w)
        return admissible(*(col[:3][None,:] for col in x))[0]
    ties = 0
    for m,cell in panel.items():
        i = dates.index(m)
        require(i>=2,'Preceding natural month (including April 2025)')
        q = cell['q']
        growth = np.log(q[:,1]/q[:,0])
        allowed = admissible(growth,growth,EPS)
        ties += int((allowed.sum(1)>1).sum())
        # Every parent carries equal weight within its own target. Tie handling
        # is within an address and cannot change that address's total mass.
        weights = allowed/allowed.sum(1,keepdims=True)
        pmodel = weights.reshape(-1,8,6).mean(1).mean(0)
        np.testing.assert_allclose(pmodel,distribution(allowed),atol=EPS,rtol=0.)
        rows[m] = dict(model=pmodel.tolist(),allowed=order(i).tolist(),
                       lag=distribution(order(i-1)[None,:]).tolist(),uniform=UNIFORM.tolist(),calendar=None)
    for m,r in rows.items():
        other = [d for d in rows if d[-2:]==m[-2:] and d!=m]
        require(len(other)<=1,'At most two printed years')
        if other:
            r['calendar'] = rows[other[0]]['model']
    pair = [(a,b) for a in rows for b in rows if a<b and a[-2:]==b[-2:]]
    joint = []
    for a,b in pair:
        z = bounds([rows[a],rows[b]],'calendar')
        joint.append(z['difference'])
    z = summarize(rows,groups)
    z['swap_pairs'] = dict(pairs=len(pair),wins=sum(t[1]<-EPS for t in joint),
                           losses=sum(t[0]>EPS for t in joint))
    z['ties'] = ties
    return rows,z


def compute(lab):
    code = signature()
    home = basis.folder(lab)
    signed = read(check.PUBLIC)
    check.verify(signed)
    tables,s = scale.tables.load(lab)
    require(s==read(scale.PUBLIC)['source'],'Same common table')
    packets = []
    for ed in 'AB':
        groups = check.rings.frozen(lab,ed)
        panel,proof = check.original.extract(lab,ed)
        require(proof==signed['reference'],'Identical route history')
        raw,brief = {},{}
        for k,w in scale.WIDTHS.items():
            raw[k],brief[k] = score(panel,tables['single29'],groups,w)
        file = home/f'rank{ed}.json'
        basis.seal(file,raw)
        info = dict(id=842,private=digest(file),code=code,results=brief)
        basis.seal(home/f'rank_summary{ed}.json',info)
        packets.append(info)
    require(packets[0]==packets[1] and signature()==code,'Paired rank predictions')
    return packets[0]


def verify(d):
    require(d['id']==842 and d['code']==signature() and len(bytes.fromhex(d['private']))==32,'Signed ranks')
    for key in scale.WIDTHS:
        t = d['results'][key]
        require(t['all']['uniform']['n']==t['all']['lag']['n']==22
                and t['all']['calendar']['n']==2*t['swap_pairs']['pairs']==20,'All complete comparisons')
        for m in ('uniform','lag','calendar'):
            v = t['all'][m]
            require(v['drop'][0]<=v['difference'][0]+EPS and v['difference'][0]<=v['difference'][1]+EPS
                    and v['difference'][1]<=v['drop'][1]+EPS,'Deletion contains complete mean')
    r = d['results']['printed']
    if not r['all']['uniform']['ambiguous'] and not r['ties']:
        target = read(check.PUBLIC)['results']['printed']['all']['rank_q']['equal_month_fraction']
        require(abs(r['decomposition']['mass'][0]-target)<=EPS,'Same probability as the original orders')
    return r['all'],r['decomposition']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Original production controls')
    body = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(body))
    if a.publish:
        basis.seal(PUBLIC,body)
