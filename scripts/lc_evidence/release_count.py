"""Minimum number of individual log changes needed for a nonpositive sample covariance."""
import argparse
from math import comb
from pathlib import Path

import numpy as np

from . import release_influence as e
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory, read,
                     require, write_json)

FILES = [*e.FILES, e.OUT, Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_influence_count_20261220.json'


def count(a,b,k):
    """Branch and bound over re-centered sums of products.

    For a deleted subset S, the lost sum is sum(a*b) over S plus the product
    of the two deleted sums divided by the remaining sample size. Bound that
    product via independent extreme sums of a+b and a-b. Require complete
    coverage even for pruned branches and retain a witness.
    """
    n = len(a)
    require(0 < k < n-1 and abs(a.sum())+abs(b.sum()) < 1e-10, 'Centering')
    order = np.argsort(-a*b,kind='stable')
    w = (a*b)[order]
    plus = (a+b)[order]
    minus = (a-b)[order]
    sums = np.r_[0,np.cumsum(w)]
    lo, hi = {}, {}
    for i in range(n):
        for key, v in enumerate((plus,minus)):
            z = np.sort(v[i:])
            lo[i,key] = np.r_[0,np.cumsum(z)]
            hi[i,key] = np.r_[0,np.cumsum(z[::-1])]
    denom = 4*(n-k)
    best = -np.inf
    visited = 0
    pruned = 0
    winner = None
    def visit(i, r, v, p, m, picked):
        nonlocal best, winner, visited, pruned
        if r == 0:
            visited += 1
            score = v+(p*p-m*m)/denom
            if score > best:
                best, winner = score, picked
            return
        a1, b1 = p+lo[i,0][r], p+hi[i,0][r]
        a2, b2 = m+lo[i,1][r], m+hi[i,1][r]
        top = v+sums[i+r]-sums[i]+(max(a1*a1,b1*b1)-max(0.,a2,-b2)**2)/denom
        if top < best-1e-10:
            pruned += comb(n-i,r)
            return
        for j in range(i,n-r+1):
            visit(j+1,r-1,v+w[j],p+plus[j],m+minus[j],picked+[int(order[j])])
    visit(0,k,0.,0.,0.,[])
    require(pruned+visited==comb(n,k),'Enumeration size')
    return float(a@b-best), sorted(winner), visited, pruned


def run(base, out):
    sig = fingerprints(FILES)
    before = e.validate(read(e.OUT))
    rows = e.routes.setup.po.sp.sc.panel(base)
    p = np.diff(np.log([float(v['monthly_spot'])/float(v['cpi']) for v in rows]))
    q = np.diff(np.log([float(v['book_t']) for v in rows]))
    a, b = (p-p.mean())/p.std(), (q-q.mean())/q.std()
    close(float(a@b/len(a)), before['full']['r'], 1e-12)
    results = []
    witness = []
    for k in range(1,len(a)-1):
        loss, cut, visited, pruned = count(a,b,k)
        x, y = np.delete(a,cut), np.delete(b,cut)
        close(loss, float((x-x.mean())@(y-y.mean())), 1e-10)
        initial = [v for v in before['range'] if v['k']==k and not v['consecutive']]
        if initial:
            low = initial[0]['low']
        else:
            _, z, _, _, _ = e.limits(p[None], q[None], k)
            low = float(z[0])
        require((low>0) == (loss>0), 'Independent enumeration')
        results.append(dict(k=k, visited=visited, pruned=pruned, min_centered_sum=loss, min_corr=low))
        witness.append(dict(**results[-1], witness_corr=float(e.routes.corr(x,y)),
                            months=','.join(rows[j+1]['month'] for j in cut)))
        print(k, low, loss, visited, pruned, flush=True)
        if loss <= 0:
            break
    rec = validate(dict(sha256_lf=sig, observed=before['full']['r'], results=results))
    return finish(private_directory(out), rec, {'removal_witness.csv':witness})


def validate(rec):
    check_hashes(rec, FILES)
    close(rec['observed'], e.validate(read(e.OUT))['full']['r'], 1e-12)
    for i, v in enumerate(rec['results'],1):
        require(v['k'] == i and v['visited']+v['pruned'] == comb(34,i) and
                (v['min_corr'] > 0) == (v['min_centered_sum'] > 0) == (i < len(rec['results'])),
                'Sign boundary')
    require(len(rec['results']) > 0, 'Empty deletion record')
    return rec


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    if args.base or args.out:
        require(args.base and args.out, 'Both inputs')
        ans = run(args.base, args.out)
        if args.publish:
            write_json(OUT, ans)
    else:
        require(not args.publish, 'No full run')
        ans = validate(read(OUT))
    print('Minimum removal count',len(ans['results']))
