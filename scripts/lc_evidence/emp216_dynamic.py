"""#345. Re-evaluate frozen early/late-information contrasts with package-216 spot records.

No new LP, eigensystem, price calendar, fitted direction or scale. Monthly
quote choices enter growth, its neighbor and the spread simultaneously.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import emp216_source as s, emp_visibility as v, emp_visibility_lags as lag
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish,
                     private_directory, read, require, write_json)

DOC = ROOT/'references/lc_evidence_emp216_dynamic_20261225.json'
PLAN = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*lag.FILES, lag.OUT, *s.FILES, s.OUT,
                            DOC, Path(__file__).resolve()]))
FIELDS = PLAN['fields']
DAYS = dict(prior=14, extended=10)
N_WIDE = dict(prior=644, extended=540)
EPS = PLAN['threshold']


def frozen():
    for name, h in PLAN['hashes'].items():
        require(digest(VERIFY/('lc_evidence_'+name+'_20261225.json'), True)==h,
                'Unchanged prior record '+name)
    main = v.validate(read(v.OUT))
    sub = lag.validate(read(lag.OUT))
    s.validate(read(s.OUT))
    sd = s.e.validate(read(s.e.OUT))['scales']
    cases = main['reports']+sub['reports']
    kept = {i:r for i, r in enumerate(cases) if r['result']=='separated'}
    require(len(cases)==104 and len(kept)==58 and sum(i<72 for i in kept)==48
            and all(r['result'] in ('overlap','separated') for r in cases),
            'All earlier positive directions')
    return kept, sd


def upper(A):
    """Upper bound on (1,u)' A (1,u), |u_i|<=1, with row-wise linear terms."""
    Q = .5*(A+A.T)
    q = np.diag(Q)[1:]
    l = abs(Q[0, 1:])
    # The best endpoint gives q+2|l|. For concave terms use the vertex
    # whenever its absolute location is at most one.
    best = q+2.*l
    inside = (q<0.) & (l<=-q)
    best[inside] = -(l[inside]**2)/q[inside]
    cap = Q[0,0]+best.sum()+2.*np.abs(np.triu(Q[1:, 1:], 1)).sum()
    return float(cap + 64.*np.finfo(float).eps*(1.+np.abs(Q).sum()))


def certify(G, r):
    ix, diag = s.e.indices(r['block'])
    coeff = np.asarray(r['weight'])
    if 'mask' in r:
        coeff = coeff*lag.weights(r['mask'])
    D = G[diag].mean(0)
    A = np.einsum('k,kij->ij', coeff, G[ix])
    m = min(r['report'], r['spectral'])
    Q = A-m*D
    lo, hi = -upper(-D), upper(D)
    require(hi>=lo>0., 'Every monthly source choice has a positive denominator')
    u = upper(Q)
    safe = -u/(hi if u<=0. else lo)
    # One attainable source pattern from signs, as a check on the enclosure.
    sign = np.r_[1., np.where(Q[0,1:]>=0., 1., -1.)]
    switch = float(-(sign@Q@sign)/(sign@D@sign))
    a, b = s.point(A)
    c, d = s.point(D)
    old, wind = m-a/c, m-b/d
    require(safe<=min(old,wind,switch)+1.e-10, 'Feasible quotes inside the bounds')
    return dict(original=old, wind=wind, interval=safe, switch=switch, dmin=lo, dmax=hi)


def parts(X, sel):
    """Log-unit lag covariances with identical adjacent pairs throughout."""
    left = sel[:-1][np.diff(sel)==1]
    now, later = X[left], X[left+1]
    p, b, q, i = (now[:, k] for k in (0, 3, 1, 2))
    pn, qn = later[:, 0], later[:, 1]
    u = pn-b
    def form(x, y):
        a = (x-x.mean(0)).T@(y-y.mean(0))/(len(x)-1)
        return .5*(a+a.T)
    out = dict(p_next_p=form(p,pn), b_next_p=form(b,pn), q_next_q=form(q,qn),
               i_next_q=form(i,qn), p_b=form(p,b), p_next_u=form(p,u),
               b_b=form(b,b), b_next_u=form(b,u))
    require(list(out)==FIELDS and
            np.max(abs(out['p_next_p']-out['p_b']-out['p_next_u']))<1.e-13 and
            np.max(abs(out['b_next_p']-out['b_b']-out['b_next_u']))<1.e-13,
            'Ex-post difference decomposition on identical pairs')
    for k in ('q_next_q','i_next_q'):
        require(not out[k][1:].any(), 'Physical terms do not change with spot prices')
    return out


def sign(x):
    tol = PLAN['sign_zero']
    return 1 if x>tol else (-1 if x<-tol else 0)


def observed(tag, X, sel):
    result = []
    for term, Q in parts(X, sel).items():
        a, b = s.point(Q)
        lo, hi = -upper(-Q), upper(Q)
        require(lo<=min(a,b)+1.e-12 and hi>=max(a,b)-1.e-12, 'Valid source envelope')
        result.append(dict(tag, term=term, pairs=int(np.sum(np.diff(sel)==1)), original=a,
                           wind=b, lower=lo, upper=hi,
                           flip=int(sign(a)!=sign(b)),
                           protected=1 if sign(lo)==1 else (-1 if sign(hi)==-1 else 0)))
    return result


def summarize(j, r, data):
    take = [x for x in data if x['index']==j]
    fields = ('original','wind','interval','switch')
    mins = {f:min(x[f] for x in take) for f in fields}
    require(abs(mins['original']-r['lower'])<1.e-9, 'Exactly replay the original gap')
    stable = sum(x['interval']>EPS for x in take)
    modes = ('certified' if mins['interval']>EPS else
             'witness' if min(mins['wind'],mins['switch'])<=EPS else 'uncertain')
    return dict(index=j, period=r['period'], block=r['block'], share=r['share'],
                target=r['target'], mask=r.get('mask'), n=len(take), **mins,
                fixed_direction=modes, certified=stable,
                min_denominator=min(x['dmin'] for x in take))


def counts(observations, period):
    stats = []
    for term in FIELDS:
        for scope in ('complete','wide'):
            take = [t for t in observations if t['period']==period and t['term']==term
                    and (scope=='wide' or t['omit']==-1)]
            result = dict(period=period, term=term, scope=scope, n=len(take),
                          switched=sum(t['flip'] for t in take))
            for source in ('original','wind','protected'):
                a = Counter(sign(t[source]) for t in take)
                result[source] = [a[-1], a[0], a[1]]
            stats.append(result)
    return stats


def run(root, join, dst):
    private_directory(dst)
    directions, scales = frozen()
    detailed, factors, summary, pool = [], [], [], []
    for period, n in PLAN['periods'].items():
        sd = np.asarray(scales[period])
        cases = {j:r for j,r in directions.items() if r['period']==period}
        for (rank, q), X, *_ in s.prices(root, join, period):
            for omit, sel in enumerate(s.e.pair.excludes(n), -1):
                tag = dict(period=period, rank=rank, quote=q, omit=omit)
                factors.extend(observed(tag, X, sel))
                G = s.coef(X/sd[None,:,None], sel)
                for j, rec in cases.items():
                    if rec['target']=='primary' and (rank!=10 or q!='close' or omit!=-1):
                        continue
                    detailed.append(dict(tag, index=j, **certify(G, rec)))
        results = [summarize(j, r, detailed) for j,r in cases.items()]
        summary.extend(results)
        pool.extend(counts(factors, period))
        print(period, 'directions', Counter(r['fixed_direction'] for r in results), flush=True)
    info = dict(sha256_lf=fingerprints(FILES), plan=PLAN, checks=summary, signs=pool,
                primary=[t for t in factors if t['rank']==10 and t['omit']==-1],
                frozen_scales=scales, unseparated=[j for j in range(104) if j not in directions],
                comparison_rows=len(detailed), term_rows=len(factors),
                structural_estimation=False, new_holdout=False)
    return finish(dst, info, {'bounds.csv':detailed, 'terms.csv':factors})


def validate(z):
    check_hashes(z, FILES)
    rules, scales = frozen()
    require(z['plan']==PLAN and z['frozen_scales']==scales and
            z['unseparated']==[j for j in range(104) if j not in rules] and
            not z['new_holdout'] and not z['structural_estimation'], 'Scope')
    require(sorted(r['index'] for r in z['checks'])==list(rules) and
            z['term_rows']==sum(N_WIDE.values())*len(FIELDS) and
            z['comparison_rows']==sum(t['n'] for t in z['checks']), 'Full grid')
    for t in z['checks']:
        r = rules[t['index']]
        cap = min(t['wind'], t['switch'])
        require(all(t[k]==r.get(k) for k in ('period','block','mask','target','share')) and
                t['n']==(1 if r['target']=='primary' else N_WIDE[r['period']]) and
                abs(t['original']-r['lower'])<1.e-9 and t['min_denominator']>0. and
                t['interval']<=min(t['original'],cap)+1.e-10 and
                t['fixed_direction']==('certified' if t['interval']>EPS else
                'witness' if cap<=EPS else 'uncertain') and 0<=t['certified']<=t['n'] and
                (t['certified']==t['n'])==(t['interval']>EPS), 'Contrast')
    require([(t['period'], t['term'], t['scope']) for t in z['signs']]==
            [(p, f, s_) for p in DAYS for f in FIELDS for s_ in ('complete','wide')], 'Sign panels')
    for x in z['signs']:
        n = N_WIDE[x['period']] if x['scope']=='wide' else 2*DAYS[x['period']]
        require(x['n']==n and 0<=x['switched']<=n and
                all(sum(x[k])==n and min(x[k])>=0 for k in ('original','wind','protected')),
                'All sign counts')
    require([(t['period'], t['quote'], t['term']) for t in z['primary']]==
            [(p, q, f) for p in DAYS for q in ('close','settle') for f in FIELDS],
            'Rank ten factors')
    for t in z['primary']:
        require(t['rank']==10 and t['omit']==-1 and t['pairs']==PLAN['periods'][t['period']]-2
                and t['lower']<=min(t['original'],t['wind'])+1.e-12
                and t['upper']>=max(t['original'],t['wind'])-1.e-12, 'Factor bounds')
    return z


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for field in ('root','join','out'):
        p.add_argument('--'+field, required=True, type=Path)
    p.add_argument('--publish', action='store_true')
    args = p.parse_args()
    result = validate(run(args.root, args.join, args.out))
    if args.publish:
        write_json(OUT, result)
    else:
        require(result==read(OUT), 'Replication')
