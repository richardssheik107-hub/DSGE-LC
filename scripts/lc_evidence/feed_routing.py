"""Do the remaining linear inventory candidates also respect dedicated processing lines?

For each sign/date the opening limit changes with the equipment signal.
Throughput depends on active hours, not on availability applied a second time.
"""
import argparse
from pathlib import Path

import numpy as np

from . import feed_width as fw
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     read, require, write_json)

sc, ff = fw.sc, fw.ff
fr, st = sc.fr, sc.st
OUT = VERIFY/'lc_evidence_feed_routing_20261223.json'
FILES = [*fw.FILES, fw.OUT, Path(__file__).resolve()]
ROUTES = list(fr.on.ROUTES)
BLOCKS = ['idle','own','toll','full_toll']
PLAN = dict(window=fw.PLAN, routes=ROUTES, blocks=BLOCKS,
            joint=['inventory','idle','own','toll'],
            scope='No portfolio restriction in the minimizations. The joint bound uses actual openings. '
                  'Full opening is a diagnostic upper capacity, not another equilibrium. '
                  'Support over sign histories is not a bound on failure frequency.')


def linear(key):
    """Log-level responses converted back to derivatives of physical slack."""
    a = fr.fa.Access(*fr.CASES[key])
    m = a.m
    signals = fr.forcing()
    _, old = fr.solve(a, fr.derivatives(a), signals)
    _, _, extra = st.solve(a)
    y = np.concatenate([np.delete(old, 3, axis=1), extra], axis=1)
    d = np.zeros((*y.shape[:2],3))
    d[:,:83] = np.delete(signals[:,:,:3], 3, axis=1)
    def anchor(k):
        return float(a.anchor[k][0])
    def level(k):
        return anchor(k)*y[:,:,fr.fa.LABELS.index(k)]
    D = m.tau*m.c0.commitment*(1.-m.e+m.e/m.loss)/m.c0.q
    close(D, m.ded, 1.e-12)
    close(abs(m.shares-m.other-D*m.mix).max(), 0., 1.e-12)
    close(anchor('toll'), D*anchor('q'), 1.e-12)
    K, T, u = anchor('capacity'), anchor('toll'), float(m.usable)
    bases, delta = {}, {}
    def add(k, b, dx):
        require(b > 0. and np.isfinite(dx).all(), 'Positive reference slack')
        bases[k] = float(b)
        delta[k] = dx/b
    add('inventory', anchor('inv'), level('inv'))
    for j, tag in enumerate(ROUTES):
        hours, production = 'a_'+tag, 'q_'+tag
        A, Q = anchor(hours), anchor(production)
        dA, dQ = level(hours), level(production)
        v, dedicated = m.mix[j], D*m.mix[j]
        # Total available K exp(-d) is a constraint on A. A measures actual activity.
        dK = level('capacity')-K*d[:,:,j]
        add('idle_'+tag, K-A, dK-dA)
        add('own_'+tag, u*m.other[j]*A-Q+v*T, u*m.other[j]*dA-dQ+v*level('toll'))
        add('toll_'+tag, u*dedicated*A-v*T, u*dedicated*dA-v*level('toll'))
        add('full_toll_'+tag, u*dedicated*K-v*T, u*dedicated*dK-v*level('toll'))
    return dict(usable=u,dedicated=float(D),mix=m.mix.tolist(),anchor=bases), delta, y


def problems(cells):
    yield from ((k, [k]) for k in cells)
    yield 'joint', ['inventory']+[field+'_'+j for field in PLAN['joint'][1:] for j in ROUTES]


def study(ref=None):
    fresh = ref is None
    width = fw.validate(read(fw.OUT))
    scale, stage = read(sc.OUT), read(st.OUT)
    market, src, _ = ff.sources()
    if fresh:
        ref = dict(sha256_lf=fingerprints(FILES), plan=PLAN, cases={})
    check_hashes(ref, FILES)
    require(ref['plan'] == PLAN, 'Scope')
    log = []
    for cell, mixes in width['cases'].items():
        name, w, tag = cell.split('/')
        lo, hi = sc.qa.PERIODS[w]
        g, target = sc.data(name, w, stage, market, src)
        norm = np.sqrt(scale['price_variance'][w]/g[:,0])
        if fresh:
            info, change, y = linear(name)
            check = fr.am.moments(y[:,:,:13].transpose(0,2,1), [lo, hi])
            close(abs(g-check).max(), 0., 1.e-11)
            terms = {k:(np.abs(x[:hi]).sum(axis=0)**2).tolist() for k,x in change.items()}
            ref['cases'][cell] = dict(technology=info, terms=terms, bounds={}, witnesses={})
        z = ref['cases'][cell]
        terms = z['terms']
        require(set(terms) == {'inventory'} | {k+'_'+j for k in BLOCKS for j in ROUTES}, 'Slacks')
        inventory = scale['cases'][name]['windows'][w]['terms']['range_bound']
        close(abs(np.asarray(terms['inventory'])-inventory).max(), 0., 1.e-11)
        cost = {k:np.asarray(x)*norm**2 for k,x in terms.items()}
        require(all(c.shape == (99,) and np.isfinite(c).all() and c.min() >= 0. for c in cost.values()),
                'Normalized columns')
        A,b,E,r = sc.constraints(g, target, float(tag))
        for key, labels in problems(terms):
            W = np.stack([cost[k] for k in labels])
            problem = (np.r_[np.zeros(len(g)), 1.],
                       np.vstack([np.c_[A, np.zeros(len(b))], np.c_[W, -np.ones(len(W))]]),
                       np.r_[b, np.zeros(len(W))], np.c_[E, 0.], r)
            if fresh:
                z['bounds'][key] = ff.result(*problem)
            entry = z['bounds'][key]
            x, _ = ff.assess(entry, *problem)
            close((W @ x[:-1]).max(), x[-1], 1.e-8)
            ratio = float(np.sqrt(entry['value']))
            if fresh:
                entry['ratio'] = ratio
            close(ratio, entry['ratio'], 1.e-10)
            log.append(dict(cell=cell, account=key, lower=ratio))
        for cap, mix in mixes.items():
            x = fw.dense(mix['witness'], len(g))
            actual = {k:float(np.sqrt(x*c).sum()) for k,c in cost.items()}
            close(actual['inventory'], mix['upper'], 1.e-9)
            if fresh:
                z['witnesses'][cap] = actual
            for k,h in actual.items():
                close(z['witnesses'][cap][k], h, 1.e-10)
        require(set(z['bounds']) == set(terms) | {'joint'} and list(z['witnesses']) == list(mixes),
                'All accounts and portfolios')
        if fresh:
            print(cell, z['bounds']['joint']['ratio'], flush=True)
    require(list(ref['cases']) == list(width['cases']), 'Unresolved cases')
    return ref, log


def validate(v):
    return study(v)[0]


def run(out):
    private_directory(out)
    v, log = study()
    return finish(out, validate(v), {'slack.csv':log})


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    result = run(args.out)
    if args.publish:
        write_json(OUT, result)
