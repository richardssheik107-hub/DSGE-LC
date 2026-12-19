"""One extra endogenous date. Simultaneous nonlinear conditions with inventory complementarity."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from . import carry_choice as c
from .record import HERE, check_hashes, digest, fingerprints, private_directory, read, require

SCOPE = HERE/'carry_tree_scope.json'
PLAN = read(SCOPE)
FILES = [*c.FILES, SCOPE, Path(__file__).resolve()]
d, s, peak = c.d, c.s, c.peak
B, K, D = 8, d.K, d.K+1
R, H = 1+B+B**2, PLAN['H']


def layers(u):
    return u[:1], u[1:B+1], u[B+1:]


def successor(m, x, a, close):
    twins = m.successors(x, a)
    x1 = twins[:, ::2].reshape(-1, m.ns)
    return x1, np.repeat(close, B)


def vector(m, x, a, next_a, y, end, active):
    # Inactive coordinates have an identity row. Their values never enter physical quantities.
    n = len(x)
    f = {k:np.repeat(v, 2, axis=0) for k, v in next_a.items()}
    f = d.expanded(f, n)
    return np.c_[m.conditions(x, a, f).reshape(n, K),
                 np.where(active, c.gap(m, a, end, f)/m.c0.spot, y[:, K])]


def active_set(head, children):
    return np.r_[np.array([head], bool), np.asarray(children, bool), np.zeros(B*B, bool)]


class Tree:
    def __init__(self, m, x, opening, mask):
        self.m, self.x, self.opening, self.mask = m, x, opening, mask
        require(mask.shape == (R,) and not mask[1+B:].any(), 'B starts with zero inventory')
        require(np.array_equal(m.eps[::2, :3], m.eps[1::2, :3]) and np.all(m.prob == 1/16),
                'Adjacent collateral branches')

    def current(self, u):
        m = self.m
        x = self.x.astype(u.dtype, copy=False)
        prev = self.opening
        out = []
        for idx, (y, active) in enumerate(zip(layers(u), layers(self.mask), strict=True)):
            end = y[:, K]*m.c0.q*active
            a = c.controls(m, x, prev, end, y[:, :K])
            out.append((x, a, y, end, active))
            if idx < 2:
                x, prev = successor(m, x, a, end)
        return out

    def upstream(self, blocks):
        rows = []
        for (x, a, y, end, active), (_, b, *_) in zip(blocks, blocks[1:]):
            rows.append(vector(self.m, x, a, b, y, end, active))
        return rows

    def __call__(self, u):
        m = self.m
        blocks = self.current(u)
        x, a, y, end, active = blocks[-1]
        f = d.expanded(d.terminal(m, m.successors(x, a)), B*B)
        last = np.c_[m.conditions(x, a, f).reshape(B*B, K), y[:, K]]
        r = np.vstack([*self.upstream(blocks), last])
        require(r.shape == (R, D) and np.isfinite(r).all(), 'Three-date residual')
        return r

    def update(self, u):
        blocks = self.current(u)
        masks, info = [], []
        for (x, a, y, end, active), (_, b, *_) in zip(blocks, blocks[1:]):
            f = d.expanded({k:np.repeat(v, 2, axis=0) for k, v in b.items()}, len(x))
            gap = c.gap(self.m, a, end, f)
            masks.extend(np.where(active, end > 0, gap < 0))
            info.extend(dict(active=b, stock=i, gap=g) for b, i, g in zip(active, end, gap, strict=True))
        return active_set(masks[0], masks[1:]), info

    def jac(self, u):
        # F0 depends on u0,u1. F1 on u0,u1,u2. F2 on all ancestors, including u0 directly.
        block = {(i, j):np.empty((B**i, D, D)) for i in range(3) for j in range(i+1)}
        top = [np.empty((B**(i+1), D, D)) for i in range(2)]
        for j in range(3):
            for k in range(D):
                if k == K and not layers(self.mask)[j].any():
                    for i in range(j, 3):
                        block[i,j][:, :, k] = 0.
                    block[j,j][:, k, k] = 1.
                    if j:
                        top[j-1][:, :, k] = 0.
                    continue
                z = u.astype(complex)
                layers(z)[j][:, k] += H*1j
                res = layers(self(z).imag/H)
                for i in range(j, 3):
                    block[i,j][:, :, k] = res[i]
                if j:
                    for b in range(B):
                        z = u.astype(complex)
                        layers(z)[j][b::B, k] += H*1j
                        top[j-1][b::B, :, k] = self.upstream(self.current(z))[j-1].imag/H
        return (block[0,0][0], top[0], block[1,0], block[1,1], top[1],
                block[2,0], block[2,1], block[2,2])


def mv(matrix, x):
    return np.einsum('ijk,ik->ij', matrix, x)


def aggregate(v):
    return v.reshape((-1, B)+v.shape[1:]).sum(axis=1)


def product(mat, v):
    a, b, f, g, e, h, j, k = mat
    x, y, z = layers(v)
    return np.vstack([a@x[0]+mv(b,y).sum(axis=0), f@x[0]+mv(g,y)+aggregate(mv(e,z)),
                      h@x[0]+mv(j,y.repeat(B,axis=0))+mv(k,z)])


def step(mat, r):
    a,b,f,g,e,h,j,k = mat
    x,y,z = layers(r)
    bottom = np.linalg.solve(k, np.concatenate([h,j,z[:,:,None]], axis=2))
    r0, r1, offset = bottom[:,:,:D], bottom[:,:,D:2*D], bottom[:,:,2*D]
    f1 = f-aggregate(e@r0)
    g1 = g-aggregate(e@r1)
    y1 = y-aggregate(mv(e, offset))
    middle = np.linalg.solve(g1, np.concatenate([f1, y1[:,:,None]], axis=2))
    link, spring = middle[:,:,:D], middle[:,:,D]
    schur = a-(b@link).sum(axis=0)
    first = np.linalg.solve(schur, -x[0]+mv(b,spring).sum(axis=0))
    following = -spring-link@first
    last = -offset-r0@first-mv(r1,following.repeat(B,axis=0))
    du = np.vstack([first, following, last])
    gap = peak(product(mat, du)+r)/(1+peak(r))
    require(gap < PLAN['linear'], 'Schur solve')
    return du, dict(schur=float(np.linalg.cond(schur)), linear=gap)


def solve(fn, u):
    r = fn(u)
    history = [dict(size=peak(r), initial=u[0,K])]
    checks, rejects = [], []
    for j in range(PLAN['updates']):
        if peak(r) <= PLAN['target']:
            break
        mat = fn.jac(u)
        unit = np.cos(.2+np.arange(u.size)).reshape(u.shape)
        direct = fn(u+1j*H*unit).imag/H
        err = peak(direct-product(mat,unit))/(1+peak(direct))
        require(err < PLAN['product'], 'Jacobian completeness')
        checks.append(err)
        for k in range(PLAN['steps']):
            delta, info = step(mat, r)
            for h in range(PLAN['halves']+1):
                z = u+delta*2.**(-h)
                try:
                    test = fn(z)
                except (ValueError, OverflowError, FloatingPointError, ZeroDivisionError) as ex:
                    rejects.append(dict(j=j, k=k, h=h, reason=str(ex)))
                    continue
                if peak(test) < peak(r):
                    u, r = z, test
                    history.append(dict(j=j, k=k, h=h, size=peak(r), initial=u[0,K], **info))
                    break
                rejects.append(dict(j=j, k=k, h=h, size=peak(test)))
            else:
                break
            if peak(r) <= PLAN['target']:
                break
    new, margins = fn.update(u)
    return dict(history=history, derivatives=checks, rejected=rejects, target=peak(r) <= PLAN['target'],
                start_active=fn.mask.tolist(), requested=new.tolist(), margins=margins, controls=u.tolist())


def start(m, parent, solves, stage, ratio):
    filename = d.name(None, ratio)
    path = parent/stage
    idx = read(path/'index.json')
    check_hashes(idx, d.FILES)
    require(digest(path/filename) == idx['files'][filename], 'Zero root')
    ref = read(path/filename)
    require(ref['draw'] is None and ref['ratio'] == ratio and ref['target'], 'Invalid zero seed')
    x, _ = s.initial(m, None)
    zero = np.array(ref['controls'])
    u0 = np.r_[zero[0], 0., zero[1:].ravel()]
    initial = c.Joint(m, x, ratio*m.c0.q)
    active = initial.top(u0)[0][-1] < 0
    source = idx['files'][filename]
    if active:
        idx = read(solves/'index.json')
        check_hashes(idx, c.FILES)
        rec = read(solves/filename)
        require(digest(solves/filename) == idx['files'][filename] and rec['source'] == source, 'Carry seed')
        if rec['target'] and rec['controls'][K] > 0:
            u0 = np.array(rec['controls'])
            source = idx['files'][filename]
    h, y = c.split(u0)
    require(peak(y[::2]-y[1::2]) < 1.e-8, 'Seed control symmetry')
    _, nxt, b = initial.top(u0)
    x2 = m.successors(nxt,b)[::2,::2].reshape(-1,m.ns)
    leaf = np.vstack([d.normalize(m, x2[j:j+B]) for j in range(0,len(x2),B)])
    u = np.vstack([h, np.c_[np.vstack([y[::2],leaf]), np.zeros(B+B*B)]])
    return x, active_set(active, np.zeros(B, bool)), u, source


def regime(m, x, opening, mask, u):
    seen, trials = set(), []
    for _ in range(PLAN['regimes']):
        if tuple(mask) in seen:
            return dict(target=False, trials=trials, error='Repeated set')
        seen.add(tuple(mask))
        fn = Tree(m, x, opening, mask)
        candidate = solve(fn, u)
        trials.append(candidate)
        if not candidate['target']:
            return dict(target=False, trials=trials, error='Nonlinear system')
        update = np.array(candidate['requested'])
        if np.array_equal(update, mask):
            return dict(target=True, trials=trials)
        u, mask = np.array(candidate['controls']), update
        u[~mask,K] = 0.  # start the newly imposed zero-regime equality at its own exact value
    return dict(target=False, trials=trials, error='Regime count')


def run(base, root, source, parent, solves, out):
    m, prior = d.header(base, root, source)
    sig = fingerprints(FILES)
    if not out.exists():
        private_directory(out)
    require(not (out/'index.json').exists(), 'Already sealed')
    t = monotonic()
    files = {}
    for stage, ratio in PLAN['grid']:
        key = d.name(None, ratio)
        row = dict(sha256_lf=sig, ratio=ratio, stage=stage, policy=prior['policy'])
        x, mask, u, sha = start(m, parent, solves, stage, ratio)
        row['seed'] = sha
        if not (out/key).exists():
            try:
                with np.errstate(invalid='raise', over='raise', divide='raise'):
                    row.update(regime(m, x, ratio*m.c0.q, mask, u))
            except (ValueError, OverflowError, FloatingPointError, ZeroDivisionError, np.linalg.LinAlgError) as e:
                row.update(target=False,error=str(e))
            d.dump(out/key, row)
        else:
            stored = read(out/key)
            require(all(stored[k] == v for k,v in row.items()), 'Checkpoint identity')
            row = stored
        files[key] = digest(out/key)
        print(key, round(monotonic()-t,1), row['target'], row.get('error'),
              [v['history'][-1] for v in row.get('trials', [])], flush=True)
    require(sig == fingerprints(FILES), 'Changed tree input')
    d.dump(out/'index.json', dict(sha256_lf=sig, policy=prior['policy'], files=files))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for var in ('base', 'root', 'source', 'parent', 'solves', 'out'):
        parser.add_argument('--'+var, type=Path, required=True)
    run(**vars(parser.parse_args()))
