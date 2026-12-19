"""Conditional transfer of a stock endowment across two decision dates, B at t=2."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from . import depth_solve as d
from .record import HERE, check_hashes, digest, fingerprints, private_directory, read, require

s = d.s
SCOPE = HERE/'carry_choice_scope.json'
PLAN = read(SCOPE)
FILES = [*d.FILES, SCOPE, Path(__file__).resolve()]
N, K = d.N, d.K
H = PLAN['complex']
peak = d.peak


def controls(m, x, opening, closing, u):
    """Compute sales, production, labour and budgets for each state before bond clearing."""
    p = m.p
    pos = m.positive_anchor * u[:, :-2]
    h = u[:, -2:] * m.c0.q
    q = pos[:, 0].copy()
    sale = q + p.inventory_survival*opening - closing
    require(np.all(np.isfinite(u)) and pos.real.min() > 0 and (sale - x[:, 5]).real.min() > 0,
            'Out of interior')
    pos[:, 0] = sale
    a = m.recover(x, pos, np.c_[h, -h.sum(axis=1)])
    a['q'] = q
    a['nw'] = a['nd'] + a['n0'] + q/p.al
    a['cq'] = (a['m']*q + p.alpha_q/(p.nu_q+1)*q**(p.nu_q+1)/a['capacity']**p.nu_q
               + p.adjustment_q/2*(q-x[:, 4])**2)
    b, old = x[:, m.bslice], x[:, m.hslice]
    pay = a['spot'] - x[:, m.findex]
    store = p.storage_linear*closing + p.storage_quadratic/2*closing**2
    y, w, discount = a['consumption'], a['w'], a['bond_price']
    nxt = a['next_bonds']
    nxt[:, 0] = (b[:, 0] + w*a['nw'] - y[:, 0])/discount
    nxt[:, 1] = (b[:, 1] + a['spot']*sale - w*q/p.al - a['cq'] - a['cj'] - store
                 + old[:, 0]*pay - y[:, 1])/discount
    fin = (-b.sum(axis=1)-old.sum(axis=1)*pay-y[:, 3])/discount
    a['raw_bond_sum'] = nxt[:, :3].sum(axis=1) + fin
    nxt[:, 3] = -nxt[:, :3].sum(axis=1)
    return a


def gap(m, a, closing, f):
    p = m.p
    sdf = p.beta*(f['consumption'][:, :, 1]/a['consumption'][:, None, 1])**(-p.gamma[1])
    return (a['spot'] + p.storage_linear + p.storage_quadratic*closing -
            p.inventory_survival*((sdf*f['spot']) @ m.prob))


def split(u):
    return u[:K+1], u[K+1:].reshape(N, K)


class Joint:
    def __init__(self, m, x, opening):
        self.m, self.x, self.opening = m, x, opening

    def top(self, u):
        m = self.m
        x = self.x.astype(u.dtype, copy=False)
        head, tail = split(u)
        stock = head[K]*m.c0.q
        a = controls(m, x, self.opening, stock, head[None, :K])
        nxt = m.successors(x, a)[0]
        b = controls(m, nxt, stock, 0., tail)
        f = d.expanded(b, 1)
        return np.r_[m.conditions(x, a, f), gap(m, a, stock, f)/m.c0.spot], nxt, b

    def __call__(self, u):
        top, nxt, b = self.top(u)
        f = d.terminal(self.m, self.m.successors(nxt, b))
        r = np.r_[top, self.m.conditions(nxt, b, d.expanded(f, N))]
        require(np.isfinite(r).all(), 'Non-finite carry system')
        return r

    def jac(self, u):
        full = []
        down = []
        up = np.empty((N, K+1, K))
        for j in range(K+1):
            q = u.astype(complex)
            q[j] += H*1j
            full.append(self(q).imag/H)
        for j in range(K):
            q = u.astype(complex)
            split(q)[1][:, j] += H*1j
            down.append(split(self(q))[1].imag/H)
            for i in range(N):
                q = u.astype(complex)
                split(q)[1][i, j] += H*1j
                up[i, :, j] = self.top(q)[0].imag/H
        cols = np.stack(full, axis=1)
        return cols[:K+1], up, cols[K+1:].reshape(N, K, K+1), np.stack(down, axis=-1)


def product(matrix, vec):
    A, B, C, D = matrix
    x, y = split(vec)
    return np.r_[A@x + np.einsum('ijk,ik->j', B, y), (C@x + np.einsum('ijk,ik->ij', D, y)).ravel()]


def newton(matrix, residual):
    A, B, C, D = matrix
    x, y = split(residual)
    w = np.linalg.solve(D, np.concatenate([C, y[:, :, None]], axis=2))
    L, offset = w[:, :, :-1], w[:, :, -1]
    schur = A - (B@L).sum(axis=0)
    a = np.linalg.solve(schur, -x + np.einsum('ijk,ik->j', B, offset))
    step = np.r_[a, (-offset-L@a).ravel()]
    err = peak(product(matrix, step)+residual)/(1+peak(residual))
    require(err < PLAN['linear_tolerance'], 'Linear solve residual')
    return step, dict(schur=float(np.linalg.cond(schur)), linear=err)


def derivative_check(fn, u, mat):
    v = np.cos(np.arange(u.size)+0.5)
    v[K] = 1.
    direct = fn(u+H*1j*v).imag/H
    prod = product(mat, v)
    err = peak(prod-direct)/(1+peak(direct))
    require(err < PLAN['product_tolerance'], 'Block product')
    checks = []
    for h in (PLAN['check_step'], PLAN['relative_step']):
        diff = (fn(u+h*v)-fn(u-h*v))/(2*h)
        checks.append(dict(step=h, relative=peak((diff-prod)/(1+abs(prod))), stock=abs(diff[K]-prod[K])))
    require(max(c['relative'] for c in checks) < PLAN['fd_tolerance'], 'Real derivative check')
    return dict(product=err, fd=checks)


def solve(fn, u):
    u = u.copy()
    r = fn(u)
    goal = PLAN['target']
    log = [dict(size=peak(r), ratio=u[K])]
    diagnostics, rejects = [], []
    for j in range(PLAN['updates']):
        if peak(r) <= goal:
            break
        mat = fn.jac(u)
        diagnostics.append(derivative_check(fn, u, mat))
        for k in range(PLAN['iterations']):
            delta, info = newton(mat, r)
            for h in range(PLAN['halvings']+1):
                trial = u + 2.**(-h)*delta
                try:
                    t = fn(trial)
                except (ValueError, OverflowError, FloatingPointError, ZeroDivisionError) as e:
                    rejects.append(dict(j=j, k=k, h=h, message=str(e)))
                    continue
                if peak(t) < peak(r):
                    u, r = trial, t
                    log.append(dict(size=peak(t), ratio=u[K], j=j, k=k, h=h, **info))
                    break
                rejects.append(dict(j=j, k=k, h=h, size=peak(t)))
            else:
                break
            if peak(r) <= goal:
                break
    return dict(target=peak(r) <= goal, controls=u.tolist(), history=log, checks=diagnostics, rejects=rejects)


def design(m, parent):
    for stage in PLAN['stages']:
        folder = parent/stage
        idx = read(folder/'index.json')
        check_hashes(idx, d.FILES)
        require(set(idx['files']) == {d.name(*z) for z in d.grid(stage)}, 'Incomplete input')
        for draw, ratio in d.grid(stage):
            name = d.name(draw, ratio)
            require(digest(folder/name) == idx['files'][name], 'Liquidation digest')
            rec = read(folder/name)
            check_hashes(rec, d.FILES)
            require(rec['draw'] == draw and rec['ratio'] == ratio, 'Liquidation state')
            if not rec['target']:
                continue
            y = np.asarray(rec['controls'])
            u = np.r_[y[0], 0., y[1:].ravel()]
            x, _ = s.initial(m, draw)
            fn = Joint(m, x, ratio*m.c0.q)
            r, rest = split(fn(u))
            require(max(peak(r[:K]), peak(rest)) <= d.GOAL+PLAN['match'], 'Zero regime identity')
            initial_gap = float(r[K]*m.c0.spot)
            if initial_gap < 0 or (draw is None and ratio in PLAN['control']):
                meta = dict(stage=stage, source=idx['files'][name], draw=draw, ratio=ratio,
                            gap0=initial_gap, policy=rec['policy'])
                yield name, fn, u, meta


def run(base, root, source, parent, out):
    m, idx = d.header(base, root, source)
    sig = fingerprints(FILES)
    files = {}
    output = private_directory(out)
    start = monotonic()
    for name, fn, u, meta in design(m, parent):
        require(meta['policy'] == idx['policy'], 'B drift')
        record = dict(**meta, sha256_lf=sig)
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                record.update(solve(fn, u))
        except (ValueError, OverflowError, FloatingPointError, ZeroDivisionError, np.linalg.LinAlgError) as e:
            record.update(target=False, error=str(e))
        d.dump(output/name, record)
        files[name] = digest(output/name)
        print(name, round(monotonic()-start, 1), meta['gap0'], record['target'], record.get('error'),
              record.get('history', [{}])[-1].get('ratio'), flush=True)
    require(sig == fingerprints(FILES), 'Input changed during carry run')
    d.dump(output/'index.json', dict(sha256_lf=sig, files=files, policy=idx['policy']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('base', 'root', 'source', 'parent', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
