"""Which observation sets are needed for the extended daily-rate overlap?"""
import argparse
from pathlib import Path

import numpy as np

from . import emp_daily as m
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish,
                     private_directory, read, require, write_json)

DOC = ROOT/'references/lc_evidence_emp_daily_support_20261225.json'
OUT = VERIFY/DOC.name
PLAN = read(DOC)
FILES = list(dict.fromkeys([*m.FILES, m.OUT, DOC, Path(__file__).resolve()]))
v, e = m.v, m.e


def selections():
    clock, removal = np.divmod(np.arange(540),27)
    for name,k in PLAN['groups'].items():
        for j in range(k):
            mask = {'single_omission': removal==j+1, 'exclude_omission': removal!=j+1,
                    'one_clock': clock==j, 'one_rank': clock//2==j}[name]
            yield name, j, np.flatnonzero(mask)


def minimum_weight(gap_kept, gap_added):
    """Necessary mass for a tolerance match, conditional on the fixed normalization."""
    if gap_kept<=m.EPS:
        return 0.
    require(gap_added<=m.EPS+1.e-9 and gap_added<gap_kept, 'Reconcile full witness')
    return float(max(0., gap_kept-m.EPS)/(gap_kept-gap_added))


def rays(ops, data, witness):
    # Recreate feasible physical directions from the archived full-set fit.
    # If the same support remains sufficient, one LP already verifies feasibility.
    errors, ix = e.unit(data['M'][-6:], 'dynamic')
    tags = []
    points = []
    for a in witness['model']:
        tag = {k:t for k,t in a.items() if k!='mass'}
        if 'report' in a:
            i, = np.flatnonzero(ix==a['report'])
            pt = errors[i]
        else:
            u = np.array(a['direction'])
            labels, operators, lifts = ops[len(u)]
            i = labels.index(tuple(a['group']))
            z = np.linalg.solve(lifts[i],u)
            z /= np.linalg.norm(z)
            pt = (z@operators[i])@z
        tags.append(tag)
        points.append(pt)
    return np.array(points), tags, errors


def warm(key, y, ops, bundle):
    X, tags, error = bundle
    w, a, b, _, high, _ = e.separate(X, y)
    a, b = v.feasible(a), v.feasible(b)
    upper = float(abs(a@X-b@y).max())
    if upper>m.EPS:
        return None
    floor = v.spectral(ops,w)[0][0]
    report = float(np.min(error@w))
    lower = min(floor, report)-high
    require(lower<=upper+v.TOL,'Warm support')
    result = dict(weight=w.tolist(), spectral=floor, report=report, empirical=high, upper=upper,
                  lower=lower, result='overlap', iterations=1)
    proof = dict(model=[dict(tags[i],mass=float(a[i])) for i in np.flatnonzero(a)],
                 market=e.sparse(key,b))
    return result, proof


def quote_margin(record, polys):
    record = dict(record,block='dynamic')
    return np.array([[u['original'],u['wind'],u['interval']] for u in
                     (m.d.certify(g,record) for _,_,_,g in polys)])


def lower_only(r, y):
    w = np.array(r['weight'])
    high = float((y@w).max())
    low = min(r['spectral'],r['report'])-high
    return dict(weight=w.tolist(), spectral=r['spectral'], report=r['report'],
                empirical=high, upper=None, lower=low, result='separated', iterations=0)


def run(root, join, folder, src, base, out):
    private_directory(out)
    require(digest(m.OUT,True)==PLAN['daily_lf'],'Unchanged parent')
    cert = m.validate(read(m.OUT))
    require(digest(base/'witness.json')==cert['witness'], 'Exact parent witness')
    prior = m.references()
    target = lambda r: (r['period']=='extended' and r['share']=='free'
                        and r['block']=='dynamic' and 'mask' not in r)
    dynamic = [(i,r) for i,r in enumerate(cert['reports']) if target(r) and r['scale']=='fixed']
    j, allwide = next((i,r) for i,r in dynamic if r['target']=='wide')
    cw = read(base/'witness.json')[j]
    require(allwide['result']=='overlap' and allwide['upper']<=m.EPS, 'Parent full-set match')
    datasets = v.source(src, 'extended')
    arrays, polys, _ = m.profile(root,join,'extended',datasets)
    require([(k,q,i) for k,q,i,G in polys]==[(j,q,i) for j in range(1,11)
            for q in ('close','settle') for i in range(-1,26)], 'Group ordering')
    Y, ix = e.unit(arrays['wide'],'dynamic')
    require(np.array_equal(ix,np.arange(540)), 'Every observed calendar')
    data, _ = m.rescale(datasets,arrays,datasets['sd'])
    models = [e.S.sp.load(folder,k) for k in range(37)]
    require([z['artifact'] for z,m0 in models]==[r['artifact'] for r in
            e.S.validate(read(e.S.OUT))['records']], 'Same policies')
    pop, _ = v.population([z for _,z in models],data,26)
    ops, _ = v.tools(pop,'dynamic','free')
    bundle = rays(ops,data,cw)
    frozen = {f'347_{i}':r for i,r in dynamic}
    frozen.update({f'337_{i}':r for i,r in prior.items() if target(r)})
    stored = {tag:quote_margin(r,polys) for tag,r in frozen.items()}
    reports, witnesses, weights = [], [], []
    for kind, j, rows in selections():
        best = max(frozen, key=lambda k:float(stored[k][rows,2].min()))
        tag = dict(kind=kind, group=j, n=len(rows))
        current = dict(model=[],market=[])
        if kind!='exclude_omission' and stored[best][rows,2].min()>m.EPS:
            mode = best
            result = lower_only(frozen[best], Y[rows])
            metrics = stored[best]
        else:
            candidate = warm(rows, Y[rows], ops, bundle)
            if candidate is not None:
                result, current = candidate
                mode = 'feasible_lp'
            else:
                mode = 'spectral'
                result, current, _ = v.search(ops,dict(M=data['M'],sub=data['wide'][rows]),
                                              'dynamic','sub')
                current['market'] = [[int(rows[k]),p] for k,p in current['market']]
            metrics = quote_margin(result,polys) if result['result']=='separated' else None
        if metrics is not None:
            g = metrics[rows].min(axis=0)
            require(abs(g[0]-result['lower'])<1.e-9, 'Same set of retained profiles')
            result.update(original=float(g[0]),wind=float(g[1]),interval=float(g[2]))
            if kind=='exclude_omission':
                missing = np.arange(540) % 27 == j+1
                bound = metrics[missing].min(axis=0)
                result.update(min_mass=minimum_weight(g[0], bound[0]),
                              robust_mass=minimum_weight(g[2], bound[2]))
        reports.append(dict(tag, mode=mode, **result))
        witnesses.append(dict(tag, **current))
        print(kind, j, mode, result['result'], result['lower'], flush=True)
    # Full-profile references, disjoint by deleted month or complete calendar.
    complete, = [r for i,r in dynamic if r['target']=='clocks']
    c = quote_margin(complete,polys)
    keep = np.arange(540) % 27 == 0
    lower = c[keep].min(axis=0)
    tail = c[~keep].min(axis=0)
    for mask in range(27):
        weights.append(dict(omit=mask-1,
                            mass=sum(a for k,a in cw['market'] if k%27==mask)))
    destination = out/'witness.json'
    write_json(destination,witnesses)
    info = dict(sha256_lf=fingerprints(FILES),plan=PLAN,reports=reports,
                deletion_mass=minimum_weight(lower[0],tail[0]),
                robust_deletion_mass=minimum_weight(lower[2],tail[2]),
                witness=digest(destination), estimation=False)
    return finish(out,info,{'parent_weights.csv':weights})


def validate(info):
    check_hashes(info,FILES)
    require(info['plan']==PLAN and not info['estimation'] and
            0<=info['robust_deletion_mass']<=info['deletion_mass']<=1.+v.TOL
            and len(info['witness'])==64 and len(info['reports'])==82, 'Full scope')
    masses = []
    for r,(name,j,rows) in zip(info['reports'],selections(),strict=True):
        require((r['kind'],r['group'],r['n'])==(name,j,len(rows)) and
                np.linalg.norm(r['weight'],1)<=1.+v.TOL and len(r['weight'])==25
                and abs(r['lower']+r['empirical']-min(r['report'],r['spectral']))<v.TOL,
                'Fixed profile set')
        if r['upper'] is None:
            require(r['result']=='separated' and r['iterations']==0 and name!='exclude_omission',
                    'Inherited certificate')
        else:
            require(r['lower']<=r['upper']+v.TOL and r['result']==v.outcome(r['lower'],r['upper']),
                    'Full bracket')
        if r['result']=='separated':
            require(r['lower']>m.EPS and abs(r['original']-r['lower'])<1.e-9
                    and r['interval']<=min(r['wind'],r['original'])+v.TOL, 'Alternate quote')
            if name=='exclude_omission':
                require(0<=r['robust_mass']<=r['min_mass']+v.TOL, 'Lower weight')
                masses.append(r['min_mass'])
    require(sum(masses)<=1.+v.TOL, 'Disjoint profile classes')
    return info


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','join','folder','src','base','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish', action='store_true')
    a = p.parse_args()
    cert = validate(run(a.root,a.join,a.folder,a.src,a.base,a.out))
    if a.publish:
        write_json(OUT,cert)
    else:
        require(cert==read(OUT), 'Replication')
