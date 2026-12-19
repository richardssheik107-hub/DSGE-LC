"""Influence of arbitrary or adjacent months on the positive sample price-output correlation."""
from itertools import combinations, islice
from pathlib import Path
import argparse

import numpy as np

from . import pq_routes as routes
from .record import (HERE, VERIFY, check_hashes, close, fingerprints, finish, private_directory, read,
                     require, write_json)

SCOPE = HERE/'release_influence_scope.json'
PLAN = read(SCOPE)
FILES = list(dict.fromkeys([*routes.FILES, routes.OUT, SCOPE, Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_influence_20261220.json'


def concentration(p, q):
    a = p-p.mean(axis=1,keepdims=True)
    b = q-q.mean(axis=1,keepdims=True)
    def share(t):
        return np.max(t, axis=1)/np.sum(t, axis=1)
    return dict(r=routes.corr(p, q), sd_p=p.std(axis=1, ddof=1), sd_q=q.std(axis=1, ddof=1),
                peak_p=share(a*a), peak_q=share(b*b), peak_cross=share(abs(a*b)))


def choices(width, k, contiguous):
    require(0 < k <= width-2 and k <= PLAN['blocks'][-1], 'Removal size')
    if contiguous:
        yield np.arange(width-k+1)[:, None]+np.arange(k)
    else:
        source = combinations(range(width), k)
        while subset := list(islice(source, 8192)):
            yield np.array(subset)


def limits(p, q, k, contiguous=False):
    """Demean first for numerical accuracy. Recenter again after removing each subset."""
    n, width = p.shape
    require(q.shape == p.shape, 'Paired sample')
    idx = np.arange(n)
    x = p-p.mean(axis=1, keepdims=True)
    y = q-q.mean(axis=1, keepdims=True)
    lo, hi = np.full(n, 2.), np.full(n, -2.)
    lower = np.empty((n,k), int)
    upper = np.empty_like(lower)
    data = np.stack([x,y,x*x,y*y,x*y])
    total = data.sum(axis=2)[:,:,None]
    count = 0
    for cut in choices(width, k, contiguous):
        count += len(cut)
        kept = total-data[:,:,cut[:,0]]
        for j in range(1,k):
            kept -= data[:,:,cut[:,j]]
        a,b,c,d,e = kept
        m = width-k
        r = (e-a*b/m)/np.sqrt((c-a*a/m)*(d-b*b/m))
        require(np.isfinite(r).all(), 'Constant subset')
        for scores, best, where, sel in ((r,lo,lower,r.argmin(axis=1)), (-r,-hi,upper,r.argmax(axis=1))):
            change = scores[idx,sel] < best
            where[change] = cut[sel[change]]
        lo = np.minimum(lo,r.min(axis=1))
        hi = np.maximum(hi,r.max(axis=1))
    for bound, where in ((lo,lower), (hi,upper)):
        keep = np.ones_like(p, bool)
        keep[idx[:,None], where] = False
        check = routes.corr(p[keep].reshape(n,-1), q[keep].reshape(n,-1))
        require(float(np.max(abs(check-bound))) < PLAN['check'], 'Extremizer cross-check')
    return count, lo, hi, lower, upper


def values(base):
    data = routes.setup.po.sp.sc.panel(base)
    months = [v['month'] for v in data][1:]
    p = np.diff(np.log([float(v['monthly_spot'])/float(v['cpi']) for v in data]))[None]
    q = np.diff(np.log([float(v['book_t']) for v in data]))[None]
    stats = {k:float(v[0]) for k,v in concentration(p, q).items()}
    prior = routes.validate(read(routes.OUT))
    close(stats['r'],prior['primary']['corr'],1e-12)
    details, record = [], []
    for block in (False, True):
        for k in (PLAN['blocks'] if block else range(1,PLAN['arbitrary']+1)):
            n, lo, hi, lower, upper = limits(p,q,k,block)
            r = dict(consecutive=block, k=k, count=n, low=lo[0], high=hi[0])
            record.append(r)
            details.append(dict(**r, min_at=','.join(months[i] for i in lower[0]),
                                max_at=','.join(months[i] for i in upper[0])))
            if not block and lo[0] <= 0:
                break
    return stats, record, details


def validate(rec):
    from math import comb
    check_hashes(rec, FILES)
    require(rec['plan'] == PLAN, 'Exposure check')
    close(rec['full']['r'],routes.validate(read(routes.OUT))['primary']['corr'],1e-12)
    for block in (False,True):
        part = [v for v in rec['range'] if v['consecutive'] == block]
        seq = [v['k'] for v in part]
        require(seq == (PLAN['blocks'] if block else list(range(1,len(part)+1))) and
                (block or len(part) == PLAN['arbitrary'] or part[-1]['low'] <= 0), 'Removal support')
        for v in part:
            require(v['count'] == (35-v['k'] if block else comb(34,v['k']))
                    and -1 <= v['low'] <= v['high'] <= 1, 'Bounds')
    return rec


def run(base, out):
    sig = fingerprints(FILES)
    stats, ranges, details = values(base)
    v = validate(dict(sha256_lf=sig, plan=PLAN, full=stats, range=ranges))
    return finish(private_directory(out),v,{'market_influence.csv':details})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('base','out'):
        p.add_argument('--'+k, type=Path)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.base or a.out:
        require(a.base and a.out, 'Full replay')
        rec = run(a.base, a.out)
        if a.publish:
            write_json(OUT, rec)
    else:
        require(not a.publish, 'Full replay needed')
        rec = validate(read(OUT))
    print(rec['full'])
    print([(v['consecutive'], v['k'], round(v['low'],5)) for v in rec['range']])
