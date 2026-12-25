"""#337. Pricing observations before part of the month's news arrives.

Projection of fixed log-linear observations, not a replacement spot or
forward equilibrium. Groups independent across time and across quote sides.
"""
import argparse
from pathlib import Path

import numpy as np

from . import emp_span as e
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish,
                     private_directory, read, require, write_json)

DOC = ROOT/'references/lc_evidence_emp_visibility_20261225.json'
PLAN = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*e.FILES, e.OUT, DOC, Path(__file__).resolve()]))
GROUPS = ['free', *PLAN['shares']]
TOL = PLAN['numerical']


def designs():
    return [(key, block, share, target) for key in PLAN['periods'] for block in PLAN['blocks']
            for share in GROUPS for target in PLAN['targets']]


def source(root, key):
    require(digest(e.OUT, True)==PLAN['span_lf'], 'Fixed 333 certificate')
    cert = e.validate(read(e.OUT))
    f = root/(key+'.npz')
    require(digest(f)==cert['archive'][key] and PLAN['start']==e.PLAN['start']
            and PLAN['stock']==e.PLAN['inventory'] and PLAN['periods']==e.pair.VIEWS,
            'Identical dates and inventory definitions')
    with np.load(f, allow_pickle=False) as p:
        return dict(p)


def projected(h, t, n, sd, w):
    """Same dated shocks and production throughout. Only today's two price levels differ."""
    k = h[:, [5, 4, 7+w, 6, 0, 1]].copy()
    k[:, 3] -= h[:, 5]       # log(F/P)
    k[:, 4] -= h[:, 3]
    k[:, 5] -= h[:, 2]
    age = np.arange(t, t+n)[:, None]-np.arange(t+n)
    level = np.where((age>=0)[:, :, None, None], k[age.clip(min=0)], 0.)
    a = np.arange(n)
    def changes(x):
        v = np.diff(x, axis=0)
        v[:, :, 3] = x[1:, :, 3]
        return v/sd[None, None, :, None]
    early = changes(level)
    level[a, t+a, 0] = 0.
    level[a, t+a, 3] = 0.
    late = changes(level)
    # A withheld log spot enters the next log difference with opposite sign
    # relative to the effect on the current difference (including window entry).
    delta = early-late
    expect = np.zeros_like(delta)
    i = a[:-1]
    expect[i, t+i+1, 0] = k[0, 0]/sd[0]
    expect[i, t+i, 0] = -k[0, 0]/sd[0]
    expect[i, t+i+1, 3] = k[0, 3]/sd[3]
    require(np.max(abs(delta-expect))<1.e-12, 'Impact, growth carryover and physical invariance')
    return early, late


def quadratic(f, l, lift):
    """Apply the direction transformation before taking any cross-products."""
    def product(a, b):
        m = np.einsum('taj,tbk->abjk', a, b, optimize=True)
        return .5*(m+m.transpose(0, 1, 3, 2))
    y = f@lift
    z = l@lift
    full = product(y, y)
    lag = product(z[:, :6], z[:, 6:])
    return np.stack([full[ij] for ij in e.PAIRS]+[lag[ij] for ij in e.LAG])


def raw_maps(x):
    """QR-compress observation matrices, keeping all inner products unchanged."""
    d = x.shape[-1]
    def flat(a):
        return (a-a.mean(0))/np.sqrt(len(a)-1)
    def compress(y):
        R = np.linalg.qr(y.reshape(-1, y.shape[2]*d), mode='r')
        return R.reshape(-1, y.shape[2], d)
    full = compress(flat(x))
    lead = compress(np.concatenate([flat(x[:-1]), flat(x[1:])], axis=2))
    factors = {}
    for k in (4, 6):
        factors[k] = np.linalg.qr(full[:, :k].reshape(-1, d)/np.sqrt(k), mode='r')
    return quadratic(full, lead, np.eye(d)), factors, full, lead


def population(rules, sample, n):
    """All 444 policies / stock readings / starts, fixed at the original output weights."""
    pool = []
    labels, check = [], []
    for i, z in enumerate(rules):
        impulse = e.responses(z, n)
        ids = [0, 1, 2]+[4+j for j in e.S.sp.PLAN['families'][e.S.KEYS[i]]]
        for w in range(3):
            for t in PLAN['start']:
                x, y = projected(impulse, t, n, sample['sd'], w)
                p, q = raw_maps(x), raw_maps(y)
                check.append(p[0].diagonal(axis1=1, axis2=2).T)
                labels.extend((i, w, t, j) for j in ids)
                pool.append(((i, w, t), p, q))
    require(len(pool)==444 and np.array_equal(labels, sample['tags'][:-6]) and
            np.array_equal(sample['tags'][-6:, 3], np.arange(6)) and
            (sample['tags'][-6:, :3]==-1).all(), 'Original source order')
    err = float(np.max(abs(np.vstack(check)-sample['M'][:-6])))
    require(err < 1.e-11, 'All early diagonal moments against 333')
    return pool, err


def normalize(p, q, block, late):
    """One common covariance direction. Fix the raw share *before* normalization."""
    use, diag = e.indices(block)
    k = len(diag)
    stacked = np.vstack([np.sqrt(1.-late)*p[1][k], np.sqrt(late)*q[1][k]])
    _, s, vt = np.linalg.svd(stacked, full_matrices=False)
    require(s[-1]>0 and s[0]<PLAN['max_condition']*s[-1], 'All economic directions present')
    lift = vt.T/s
    M = (1.-late)*quadratic(p[2], p[3], lift)+late*quadratic(q[2], q[3], lift)
    err = float(abs(M[diag].mean(axis=0)-np.eye(len(s))).max())
    require(err<PLAN['identity'], 'Unit standardized variance after SVD')
    operators = M[use]
    operators = .5*(operators+operators.transpose(0, 2, 1))
    return operators, lift, (float(s[0]/s[-1]), err)


def tools(pool, block, share):
    """No padded coordinates. Separate batch for each true response rank."""
    groups, audit = {}, []
    for tag, p, q in pool:
        for late in ([0., 1.] if share=='free' else [share]):
            A, lift, (cond, err) = normalize(p, q, block, late)
            groups.setdefault(len(lift), []).append(((*tag, late), A, lift))
            audit.append((cond, err))
    out = {}
    for d, items in groups.items():
        labels, A, lift = zip(*items, strict=True)
        out[d] = labels, np.stack(A), np.stack(lift)
    require(set(out)=={3, 5, 7} and len(audit)==(888 if share=='free' else 444),
            'All early or late groups')
    return out, np.max(audit, axis=0)


def seeds(groups, sample, block):
    errors, ix = e.unit(sample['M'][-6:], block)
    points = list(errors)
    tags = [dict(report=int(j)) for j in ix]
    for d, (labels, A, lift) in groups.items():
        for j, (i, w, t, late) in enumerate(labels):
            if i not in (0, 1, 13, 25) or w!=1 or t!=PLAN['start'][0]:
                continue
            for u in np.eye(d):
                z = np.linalg.solve(lift[j], u)
                z /= np.linalg.norm(z)
                points.append((z@A[j])@z)
                tags.append(dict(group=list(labels[j]), direction=u.tolist()))
    return errors, np.array(points), tags


def spectral(groups, weight):
    """Support minimum over every rank-one PSD covariance, and candidate cuts."""
    proposals = []
    for d, (labels, A, lift) in groups.items():
        obj = np.einsum('k,jkab->jab', weight, A)
        val, vec = np.linalg.eigh(obj)
        # Every feasible covariance is a convex mixture of rank-one points.
        order = np.argsort(val[:, 0], kind='stable')[:4*PLAN['per_step']]
        for j in order:
            z = vec[j, :, 0]
            raw = lift[j]@z
            direction = raw/np.linalg.norm(raw)
            proposals.append((float(val[j, 0]), (z@A[j])@z,
                              dict(group=list(labels[j]), direction=direction.tolist())))
    proposals.sort(key=lambda u: u[0])
    return proposals


def outcome(lo, hi):
    if lo>PLAN['min_gap']:
        return 'separated'
    return 'overlap' if hi<=PLAN['min_gap'] else 'unresolved'


def feasible(mass):
    require(mass.min()>=-TOL and abs(mass.sum()-1.)<TOL, 'Nonnegative mixture')
    mass = np.maximum(mass, 0.)
    return mass/mass.sum()

def search(groups, sample, block, target):
    errors, X, tags = seeds(groups, sample, block)
    Y, ix = e.unit(sample[target], block)
    require(np.array_equal(ix, np.arange(len(Y))), 'No omitted market record')
    keep, witness, history = {}, {}, []
    lo, hi = -np.inf, np.inf
    for step in range(1, 1+PLAN['max_rounds']):
        w, a, b, _, high, _ = e.separate(X, Y)
        a, b = feasible(a), feasible(b)
        top = float(abs(a@X-b@Y).max())
        report = float((errors@w).min())
        rays = spectral(groups, w)
        lowest = rays[0][0]
        bottom = min(lowest, report)-high
        if bottom>lo:
            lo = bottom
            keep.update(weight=w.tolist(), empirical=high, report=report, spectral=lowest)
        if top<hi:
            hi = top
            witness.update(model=[dict(tags[j], mass=float(a[j])) for j in np.flatnonzero(a)],
                           market=e.sparse(ix, b))
        require(lo<=hi+TOL, 'Verified lower and attainable upper')
        history.append(dict(step=step, rows=len(X), lower=lo, upper=hi))
        if hi<=PLAN['min_gap'] or hi-lo<=PLAN['tight'] or (
                lo>PLAN['min_gap'] and hi-lo<=.001):
            break
        cuts = []
        for value, pt, tag in rays:
            if len(cuts)>=PLAN['per_step'] or value-high>=top-1.e-8:
                break
            if any(abs(pt-row).max()<1.e-10 for row in cuts) or (
                    np.max(abs(X-pt), axis=1)<1.e-10).any():
                continue
            cuts.append(pt)
            tags.append(tag)
        if not cuts:
            break
        X = np.vstack([X, cuts])
    keep.update(lower=lo, upper=hi, result=outcome(lo, hi), iterations=step,
                sources=len(witness['model']), records=len(witness['market']))
    return keep, witness, history


def run(folder, src, out):
    private_directory(out)
    prior = e.S.validate(read(e.S.OUT))['records']
    files = [e.S.sp.load(folder, i) for i in range(37)]
    require([x['artifact'] for x, z in files]==[v['artifact'] for v in prior],
            'Identical original 37 response policies')
    rules = [z for _, z in files]
    checks, witnesses, steps, ranks = [], [], [], []
    diff = []
    for key, n in PLAN['periods'].items():
        data = source(src, key)
        pool, err = population(rules, data, n)
        diff.append(err)
        print(key, 'original moment error', err, flush=True)
        for block in PLAN['blocks']:
            for share in GROUPS:
                ops, (cond, check) = tools(pool, block, share)
                ranks.append(dict(period=key, block=block, share=share, condition=cond, error=check))
                for target in PLAN['targets']:
                    ref = dict(period=key, block=block, share=share, target=target)
                    result, support, log = search(ops, data, block, target)
                    checks.append(dict(ref, **result))
                    witnesses.append(dict(ref, **support))
                    steps.extend([dict(ref, **row) for row in log])
                    print(key, block, share, target, result['result'], result['lower'],
                          result['upper'], result['iterations'], flush=True)
    dest = out/'witness.json'
    write_json(dest, witnesses)
    info = dict(plan=PLAN, sha256_lf=fingerprints(FILES), reports=checks, early_error=diff,
                max_condition=float(max(k['condition'] for k in ranks)),
                max_error=float(max(k['error'] for k in ranks)), witness=digest(dest),
                structural_estimation=False, new_equilibrium=False)
    return finish(out, info, {'iterations.csv':steps, 'ranks.csv':ranks})


def validate(v):
    check_hashes(v, FILES)
    require(v['plan']==PLAN and len(v['reports'])==72 and len(v['early_error'])==2
            and 0.<=max(v['early_error'])<1.e-11 and not v['structural_estimation']
            and not v['new_equilibrium'] and 1<=v['max_condition']<PLAN['max_condition']
            and 0<=v['max_error']<PLAN['identity'] and len(v['witness'])==64,
            'Fixed design and observation checks')
    boxes = {}
    for tag, report in zip(designs(), v['reports'], strict=True):
        require(tuple(report[k] for k in ('period','block','share','target'))==tag, 'Complete grid')
        lo, hi = report['lower'], report['upper']
        require(lo<=hi+TOL and np.isfinite([lo, hi]).all() and hi>=0 and
                abs(lo+report['empirical']-min(report['report'], report['spectral']))<TOL and
                len(report['weight'])==len(e.indices(tag[1])[0]) and
                np.linalg.norm(report['weight'], 1)<=1+TOL and
                report['result']==outcome(lo, hi) and
                0<report['iterations']<=PLAN['max_rounds'] and min(report['sources'],
                report['records'])>=1 and (tag[3]!='primary' or report['records']==1), 'Bounds')
        boxes[tag] = lo, hi
    for (period, block, share, target), (_, hi) in boxes.items():
        require(boxes[period, block, 'free', target][0]<=hi+TOL and
                boxes[period, block, share, 'wide'][0]<=hi+TOL, 'Nesting in data / timing')
        if block=='dynamic':
            require(boxes[period, 'all', share, target][0]<=hi+TOL, 'Same normalization')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('folder','src','out'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--publish', action='store_true')
    args = p.parse_args()
    result = validate(run(args.folder, args.src, args.out))
    if args.publish:
        write_json(OUT, result)
    else:
        require(result==read(OUT), 'Replication')
