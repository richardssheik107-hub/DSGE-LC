"""One-step policy projection on synthetic states, independently for every coefficient."""
import argparse
from pathlib import Path

import numpy as np

from . import feed_projection as gp, stock_refit as fit
from .record import check_hashes, digest, fingerprints, private_directory, read, require, write_json

fp = gp.fp
FILES = list(dict.fromkeys([*fit.FILES, *gp.FILES, Path(__file__).resolve()]))
PLAN = dict(training=gp.PLAN, factors=list(fit.FACTORS), degrees=[4, 5, 6],
            purpose="Lower orders are numerical checks. Same 64 x 96 training design as G6.",
            paths=16, months=60, validation_seed=202612241601, starts=[20, 36],
            limit=1.e-8, settlement=1.e-12)


def paths(base, root, s, degree):
    key = fit.key_of(s)
    night = base/'夜间推进_20261223'
    source = night/'原料随机' if s == 4 else root/'series'
    dest = night/'原料投影政策' if s == 4 and degree == 6 else root/f'fit{degree}'
    return source/key/f'order{degree}.npz', dest/key


def policy(base, root, s, degree):
    key = fit.key_of(s)
    path, _ = paths(base, root, s, degree)
    eng = fit.fj.engine(key)
    if s != 4:
        eng.FILES = fit.FILES
    meta = read(path.with_suffix('.json'))
    require(meta['case'] == fit.fj.CASES[key] and meta['order'] == degree and
            [d['degree'] for d in meta['history']] == list(range(2,degree+1)), 'Series')
    m = eng.load(path)  # Verifies data and generator hashes before reading arrays.
    fit.check(m, s)
    return eng, m, fp.a.prior.pa.qp.frozen_class(eng), meta['policy_sha256']


def train(base, root, s, degree):
    require(degree in PLAN['degrees'] and (s,degree)!=(4,6), 'Use frozen reference')
    src, out = paths(base, root, s, degree)
    engine, m, wrapper, sha = policy(base, root, s, degree)
    private_directory(out)
    f = wrapper(m, False)
    n, N = fp.PLAN['paths'], fp.PLAN['months']
    tape = fp.tapes()
    x = np.tile(m.base, (n,1))
    x[:,:4] += m.eps[tape[:,0]]*m.p.shock_scales
    states, coords, neighbors, errors = [], [], [], []
    for t in range(N):
        nxt, u, v, r = fp.draw(m, f, x, engine.KEEP)
        states.append(x.copy())
        coords.append(u)
        neighbors.append(v)
        errors.append(r)
        if t+1 < N:
            x = nxt[np.arange(n), tape[:,t+1]]
        if (t+1)%12 == 0:
            print(s, degree, t+1, abs(r).max(), flush=True)
    inp = out/'training.npz'
    with inp.open('xb') as stream:
        np.savez_compressed(stream, tape=tape, states=np.vstack(states), now=np.vstack(coords),
                            after=np.vstack(neighbors), errors=np.vstack(errors))
    skip = gp.PLAN['burn']*n
    u, v = np.vstack(coords)[skip:], np.vstack(neighbors)[skip:]
    r = np.vstack(errors)[skip:,fp.KEEP]
    obj = engine.Jets()
    require(np.array_equal(obj.policy.real[0], m.real[0]), 'Wrong linearization')
    P = gp.directions(u, m.real[0])
    A = gp.basis(u@P)
    B = np.zeros_like(A)
    for j in range(v.shape[1]):
        B += gp.basis(v[:,j]@P)/v.shape[1]
    beta, metrics = gp.correction(A, B, r, obj.b, obj.d)
    require(np.isfinite(beta).all() and digest(src) == sha, 'Projection or input mismatch')
    dst = out/'rule.npz'
    with dst.open('xb') as stream:
        np.savez_compressed(stream, proj=P, beta=beta)
    write_json(out/'metadata.json',dict(sha256_lf=fingerprints(FILES), plan=PLAN,
               key=fit.key_of(s), degree=degree, sample=digest(inp), policy=sha,
               correction=digest(dst), metrics=metrics))
    print(s, degree, metrics, flush=True)


def load(base, root, s, degree):
    key = fit.key_of(s)
    src, folder = paths(base, root, s, degree)
    if (s, degree) == (4,6):
        m, f, rec = gp.load_rule(key,folder.parent,src.parents[1])
        fit.check(m, s)
        return m, f, rec
    _, m, wrapper, sha = policy(base, root, s, degree)
    rec = read(folder/'metadata.json')
    check_hashes(rec, FILES)
    require(rec['policy'] == sha and rec['plan'] == PLAN and rec['degree'] == degree
            and rec['key'] == key and rec['sample'] == digest(folder/'training.npz')
            and rec['correction'] == digest(folder/'rule.npz'), 'Policy provenance')
    with np.load(folder/'rule.npz', allow_pickle=False) as bank:
        P, beta = bank['proj'], bank['beta']
    P.setflags(write=False)
    beta.setflags(write=False)

    class Frozen(wrapper):
        def evaluate(self, z, only_price=False):
            v = super().evaluate(z, only_price)
            b = gp.basis(z[:,:-1]@P)
            if only_price:
                v += b@beta[:,4:5]
            else:
                v[:,:m.npositive] += b@beta
            return v

    return m, Frozen(m, False), rec


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for name in ['root', 'base']:
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--degree', type=int, choices=PLAN['degrees'], required=True)
    cli.add_argument('--factor', type=int, choices=fit.FACTORS, required=True)
    args = cli.parse_args()
    with fit.design(args.factor):
        train(args.base, args.root, args.factor, args.degree)
