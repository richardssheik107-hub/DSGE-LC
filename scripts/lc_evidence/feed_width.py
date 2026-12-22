"""Branch certificates for the free-stock support left unresolved by feed_scale.

All shocks enter the same price-variance simplex. This is an envelope for a
linear reconstruction, not a count of failed paths or a positivity proof.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import feed_scale as sc
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     read, require, write_json)

ff = sc.ff
OUT = VERIFY/'lc_evidence_feed_width_20261223.json'
FILES = [*sc.FILES, sc.OUT, Path(__file__).resolve()]
PLAN = dict(base=sc.PLAN, caps=['free', 'max', 'median', 'min'], guard=1.e-10, gap=1.e-8,
            scope='All ratio-feasible cells with the earlier free-inventory range lower bound '
                  'at or below one. Constant local net exposures, not monthly hedge paths.')


def bounds(v):
    for key, model in v['cases'].items():
        for w, item in model['windows'].items():
            for test, pair in item['floors'].items():
                if pair and pair['range_bound']['ratio'] <= 1.:
                    yield key, w, test


def dense(row, n):
    x = np.zeros(n)
    for key, value in row.items():
        require(0 <= int(key) < n and np.isfinite(value), 'Sparse coefficient')
        x[int(key)] = value
    return x


def support(c, A, b, dual):
    """A weight-free lower bound: x is on the simplex, Ax<=b and y<=0."""
    y = dense(dual, len(b))
    require((y <= 0.).all(), 'Multiplier sign')
    return float(np.min(c-y@A)+y@b)-PLAN['guard']


def solve(c, A, b):
    fit = linprog(c, A, b, np.ones((1,len(c))), np.ones(1), method='highs-ds',
                  options={'dual_feasibility_tolerance': 1.e-9, 'primal_feasibility_tolerance': 1.e-9})
    require(fit.success and (fit.x >= 0.).all(), 'Chord LP')
    dual = ff.sparse(fit.ineqlin.marginals)
    close(support(c, A, b, dual), fit.fun, PLAN['gap'])
    return fit.x, dual


def line(d, low, high):
    """The chord of d*sqrt(x) on each box interval, including the lower intercept."""
    c = d/(np.sqrt(low)+np.sqrt(high))
    return c, c*np.sqrt(low*high)


def branch(d, A, b, ref=None):
    """Save only dual certificates, disjoint-interior splits and a feasible incumbent."""
    fresh = ref is None
    eye = np.eye(len(d))
    if fresh:
        ref = dict(caps=[solve(-e, A, b)[1] for e in eye])
    upper = np.array([min(1., -support(-e, A, b, y)) for e,y in zip(eye, ref['caps'], strict=True)])
    require((upper > 0.).all(), 'Positive widths')
    if fresh:
        chord = d/np.sqrt(upper)
        _, ref['root'] = solve(chord, A, b)
        ref['tree'] = {}
    root = support(d/np.sqrt(upper), A, b, ref['root'])
    best, witness, leaves = np.inf, None, []

    def visit(a, rhs, lo, hi, tree):
        nonlocal best, witness
        c, offset = line(d, lo, hi)
        if fresh:
            x, y = solve(c, a, rhs)
            value = float(d@np.sqrt(x))
            if value < best:
                best, witness = value, ff.sparse(x)
            lower = support(c, a, rhs, y)+offset.sum()
            if best-lower <= PLAN['gap']*.5:
                tree['dual'] = y
            else:
                # Cut at the current relaxation's largest chord error.
                i = int(np.argmax(d*np.sqrt(x)-c*x-offset))
                tree.update(i=i, split=float(x[i]), left={}, right={})
        if 'dual' in tree:
            leaves.append(support(c, a, rhs, tree['dual'])+offset.sum())
            return
        i, s = tree['i'], tree['split']
        require(0 <= i < len(d) and lo[i] < s < hi[i], 'Valid split')
        left, right = hi.copy(), lo.copy()
        left[i], right[i] = s, s
        visit(np.vstack([a, eye[i]]), np.r_[rhs, s], lo, left, tree['left'])
        visit(np.vstack([a, -eye[i]]), np.r_[rhs, -s], right, hi, tree['right'])

    visit(A, b, np.zeros(len(d)), upper, ref['tree'])
    if fresh:
        ref.update(witness=witness, lower=float(min(leaves)), upper=best, leaves=len(leaves),
                   initial=root)
    x = dense(ref['witness'], len(d))
    require((x >= 0.).all() and (A@x-b).max() <= 1.e-9 and (x-upper).max() <= 1.e-9, 'Witness')
    close(x.sum(), 1., 1.e-10)
    close(ref['initial'], root, 1.e-10)
    close(ref['lower'], float(min(leaves)), 1.e-10)
    close(ref['upper'], float(d@np.sqrt(x)), 1.e-10)
    require(ref['leaves'] == len(leaves) and root <= ref['upper']+1.e-9 and
            -1.e-9 <= ref['upper']-ref['lower'] <= PLAN['gap'], 'Global bracket')
    return ref, x


def compute(ref=None):
    fresh = ref is None
    prior = sc.validate(read(sc.OUT))
    stage, old = read(sc.st.OUT), read(ff.OUT)
    check_hashes(old, ff.FILES)
    market, src, capacities = ff.sources()
    if fresh:
        ref = dict(sha256_lf=fingerprints(FILES), plan=PLAN, cases={})
    check_hashes(ref, FILES)
    require(ref['plan'] == PLAN, 'Study')
    ids, log = [], []
    for key, w, label in bounds(prior):
        name = '/'.join([key, w, label])
        ids.append(name)
        if fresh:
            ref['cases'][name] = {}
        book = ref['cases'][name]
        g, t = sc.data(key, w, stage, market, src)
        var = prior['price_variance'][w]
        weights = prior['cases'][key]['windows'][w]['terms']['range_bound']
        d = np.sqrt(var*np.array(weights)/g[:,0])
        A, b, _, _ = sc.constraints(g, t, float(label))
        J, K = old['cases'][key], stage['cases'][key]
        C, r = ff.compile_window(dict(H=np.column_stack([J['H'], K['H']]), r=J['r']+K['r']), g)
        last = 0.
        for tag in PLAN['caps']:
            lim = capacities[tag]
            M, h = A, b
            if lim is not None:
                M = np.vstack([A, C-lim*r, -C-lim*r])
                h = np.r_[b, np.zeros(6)]
            obj, x = branch(d, M, h, None if fresh else book[tag])
            require(r@x > 0., 'Price surprise')
            position = float(abs(C@x).max()/(r@x))
            sigma = np.sqrt(var*x/g[:,0])
            if fresh:
                obj.update(need=position, columns={PLAN['base']['labels'][i]:float(sigma[i])
                                                  for i in np.flatnonzero(x)}, errors=(A[:3]@x).tolist())
                book[tag] = obj
            close(obj['need'], position, 1.e-9)
            require((lim is None or position <= lim+1.e-8) and obj['upper'] >= last-PLAN['gap'],
                    'Capacity and nesting')
            require(list(obj['columns']) == [PLAN['base']['labels'][i] for i in np.flatnonzero(x)],
                    'Active news')
            close(abs(np.array(list(obj['columns'].values()))-sigma[x>0]).max(), 0., 1.e-9)
            close(abs(np.asarray(obj['errors'])-A[:3]@x).max(), 0., 1.e-9)
            last = obj['lower']
            log.append(dict(model=key, dates=w, tolerance=label, ceiling=tag,
                            **{k:obj[k] for k in ('initial','lower','upper','leaves','need')}))
        require(list(book) == PLAN['caps'], 'Capacity cases')
        if fresh:
            print(name, [book[k]['upper'] for k in PLAN['caps']], flush=True)
    require(list(ref['cases']) == ids, 'Every unresolved case')
    return ref, log


def validate(v):
    return compute(v)[0]


def run(out):
    private_directory(out)
    v, log = compute()
    return finish(out, validate(v), {'bounds.csv':log})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--publish', action='store_true')
    cli = parser.parse_args()
    result = run(cli.out)
    if cli.publish:
        write_json(OUT, result)
