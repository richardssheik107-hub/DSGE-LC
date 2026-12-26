"""#565 auxiliary proof. No economic output or date-level release."""
from itertools import combinations
from pathlib import Path

import numpy as np

from . import delivery_memory_support as source
from .record import ROOT, check_hashes, digest, read, require

REG = ROOT/'references/lc_evidence_delivery_news_shared_20261226.json'
FILES = list(dict.fromkeys([*source.FILES,REG,Path(__file__).resolve()]))
box = source.box
ZERO,ONE = box.ZERO,box.ONE
EPS = box.real(read(REG)['tolerance'])
AXES = ((ONE,ZERO),(ZERO,ONE))
require(EPS==box.real(box.TOLERANCE),'Original #557 tolerance')


def feasible_point(C,d,s):
    """Search candidates for the projection of zero, returning any feasible witness."""
    def fits(x):
        return all(abs(box.dot(a,x)-b)<=w for a,b,w in zip(C,d,s,strict=True))
    origin = ZERO,ZERO
    if fits(origin):
        return origin
    lines = []
    for a,b,w in zip(C,d,s,strict=True):
        norm = box.dot(a,a)
        if not norm:
            continue
        for h in (b+w,b-w):
            x = tuple(h*z/norm for z in a)
            if fits(x):
                return x
            for other,k in lines:
                if box.det(a,other):
                    x = box.inverse((a,other),(h,k))
                    if fits(x):
                        return x
            lines.append((a,h))
    return None


def dependencies(C):
    """The minimal dependencies of two-column rows have support of size at most three."""
    for i,row in enumerate(C):
        if not any(row):
            yield {i:ONE}
    for i,j in combinations(range(len(C)),2):
        a,b = C[i],C[j]
        if any(a) and not box.det(a,b):
            k = 0 if a[0] else 1
            yield {i:b[k],j:-a[k]}
    for i,j,k in combinations(range(len(C)),3):
        a,b,c = C[i],C[j],C[k]
        yield {i:box.det(b,c),j:box.det(c,a),k:box.det(a,b)}


def certificate(C,d,s):
    """A strict lower bound on the projected target dominates the allowed widths."""
    for weights in dependencies(C):
        require(all(sum(w*C[i][k] for i,w in weights.items())==0 for k in range(2)),
                'Exact left null vector')
        if abs(sum(w*d[i] for i,w in weights.items()))>sum(abs(w)*s[i] for i,w in weights.items()):
            return tuple(weights.get(i,ZERO) for i in range(len(C)))
    return None


def system(J,gap,radii=None,tolerance=0):
    """Return either a feasible point or a separating dependency on the supplied numbers."""
    C = tuple(map(box.vector,J))
    d = tuple(map(box.real,gap))
    t = box.real(tolerance)
    require(len(C)==len(d)>0 and t>=0,'One target per row and nonnegative tolerance')
    s = (t,)*len(C)
    if radii is not None:
        bounds = box.vector(radii)
        require(min(bounds)>0,'Positive history bounds')
        C,d,s = C+AXES,d+(ZERO,ZERO),s+bounds
    point,proof = feasible_point(C,d,s),certificate(C,d,s)
    require((point is None)!=(proof is None),'Primal and dual tests agree')
    return point,proof


def inspect(J,gap,radii):
    """All four moments refer to identical shift coordinates. No nonlinear solve."""
    require(len(J)==len(gap)==4 and radii is not None,'Two moments per date and a history box')
    out = {}
    for name,sl in [('first',slice(0,2)),('later',slice(2,4)),('shared',slice(0,4))]:
        result = {}
        for label,r in [('box',radii),('unbounded',None)]:
            exact = system(J[sl],gap[sl],r)[0] is not None
            wide = system(J[sl],gap[sl],r,EPS)[0] is not None
            require(not exact or wide,'Nested tolerances')
            result[label] = (exact,wide)
        require(all(not v or w for v,w in zip(result['box'],result['unbounded'],strict=True)),
                'Relaxing history bounds preserves every witness')
        out[name] = result
    for label,pair in out['shared'].items():
        require(all(not y or (out['first'][label][i] and out['later'][label][i])
                    for i,y in enumerate(pair)),'A shared solution works separately')
    return out


def from_rows(rows,records):
    """Independently rebuild the two equal-weight layers from their eight signed pairs."""
    require(len(rows)==8 and len(records)==2 and records[0]['radii']==records[1]['radii']
            and all(set(row)=={'1','2'} for row in rows),'One common signed support and history box')
    J,gap = [],[]
    for depth,r in enumerate(records,1):
        items = [row[str(depth)] for row in rows]
        for key,field in (('level','unchanged'),('J','slope')):
            require(np.array_equal(np.mean([z[key] for z in items],axis=0),r[field]),
                    'Correct signed layer and weights')
        require(np.array_equal(np.subtract(r['request'],r['unchanged']),r['gap'])
                and r['response']==box.inspect(r['slope'],r['gap'],r['radii']),
                'Unchanged target and original single-date diagnostic')
        J.extend(r['slope'])
        gap.extend(r['gap'])
    outcome = inspect(J,gap,records[0]['radii'])
    for key,r in zip(('first','later'),records,strict=True):
        exact,wide = outcome[key]['box']
        require(exact==r['response']['exact_box'] and
                (not r['response']['within_tolerance'] or wide),'Euclidean ball inside coordinate box')
    return outcome


def verify(base):
    """Private read-only consistency check. Return no observations or economic results."""
    require(not base.resolve().is_relative_to(ROOT),'Private survey archive only')
    for ix,mode in source.local.old.h.r.keys():
        name = f'i{ix}_{mode}'
        folder = base/'开盘切线557'/name
        path,report = folder/'index.json',base/'历史支撑557'/name/'audit.json'
        record,manifest = read(report),read(path)
        check_hashes(record,source.FILES)
        check_hashes(manifest,source.local.FILES)
        dates = source.local.old.b.DATES
        items = manifest['items']
        require(record['manifest']==digest(path) and set(record['details'])==set(dates)
                and (manifest['ix'],manifest['mode'])==(ix,mode)
                and len(items)==len({r['month'] for r in items})==21,'Original signed #557 family')
        entry, = (r for r in items if r['month']=='2025-12')
        file = folder/entry['month']/'audit.json'
        witness = read(file)
        require(digest(file)==entry['digest'] and
                witness['levels']=={'2026-02':1,'2026-03':2} and witness['month']==entry['month']
                and all(witness[k]==v for k,v in manifest.items() if k!='items'),
                'One authenticated shared opening and two different layers')
        from_rows(witness['rows'],[record['details'][k] for k in ('2026-02','2026-03')])
