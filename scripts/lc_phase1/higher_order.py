"""Local Taylor expansion of the existing LC model. No policy fitting to sampled paths.

z = (scaled state deviation, common scale multiplier). The last coordinate is one
at evaluation. Its even powers capture uncertainty terms. Degree-k portfolios
are determined from degree-(k+2) SDF differences, not the rank-one tangent.
"""
from dataclasses import replace
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, permutations, product
from math import factorial
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model.dsge.linear_re import select_portfolio
from model.dsge.local_projection import LocalProjection
from model.dsge.parameters import Parameters

DESIGN = json.loads(Path(__file__).with_name('higher_order_design.json').read_text(encoding='utf8'))


def require(ok, issue):
    if not ok:
        raise ValueError(issue)


@lru_cache(maxsize=32)
def powers(dim, order):
    keys = np.array(list(combinations_with_replacement(range(dim), order)), dtype=int)
    multiplicities = np.array([factorial(order) / np.prod(
        [factorial(i) for i in np.bincount(key) if i > 1]) for key in keys])
    return keys, multiplicities


def condense(tensor):
    order, dim = tensor.ndim - 1, tensor.shape[1]
    keys, mult = powers(dim, order)
    c = tensor[(slice(None), *keys.T)] * mult
    return c


def polynomial(matrix, z, n):
    ix, _ = powers(z.shape[1], n)
    if n == 1:
        return z @ matrix.T
    features = z[:, ix[:, 0]]
    for j in range(1, n):
        features *= z[:, ix[:, j]]
    return features @ matrix.T


def push(tensor, dynamics, left=None):
    """Evaluate left @ tensor[dynamics x, ..., dynamics x] as a tensor."""
    if left is not None:
        tensor = np.tensordot(left, tensor, axes=1)
    for _ in range(tensor.ndim-1):
        tensor = np.tensordot(tensor, dynamics, axes=([1], [0]))
    return tensor


def mean_push(tensor, transition, innovations):
    """Add exactly the second and fourth even moments of the innovation column."""
    order = tensor.ndim-1
    total = np.zeros_like(tensor)
    for count in range(2, order+1, 2):
        moment = np.einsum('ni,nj->ij', innovations, innovations) / len(innovations)
        if count == 4:
            moment = np.einsum('ni,nj,nk,nl->ijkl', *(innovations,)*4, optimize=True)/len(innovations)
        require(count <= 4, 'expectations implemented through degree five')
        # All tensors are symmetric in their state indices.
        partial = push(np.tensordot(tensor, moment, axes=count), transition)
        for positions in combinations(range(order), count):
            key = [slice(None)] + [-1 if j in positions else slice(None) for j in range(order)]
            total[tuple(key)] += partial
    return total


def symmetrize(tensor):
    n = tensor.ndim-1
    ans = np.zeros_like(tensor)
    for perm in permutations(range(1, n+1)):
        ans += tensor.transpose(0, *perm)
    return ans / factorial(n)


def inverse_series(rhs, left, transition):
    """Solve X = rhs + left @ X[transition] by doubling, including neutral wealth roots."""
    v = rhs.copy()
    for _ in range(16):
        inc = push(v, transition, left)
        v += inc
        if np.max(abs(inc)) < 2e-17:
            return symmetrize(v)
        transition = transition @ transition
        left = left @ left
    raise ArithmeticError('nondecaying coefficient recursion')


def solve_coefficients(source, b, d, transition, innovations):
    """The random part inserts at least two scale indices. It is nilpotent at fixed degree."""
    order = source.ndim - 1
    left = -np.linalg.solve(b, d)
    rhs = -np.linalg.solve(b, source.reshape(len(b), -1)).reshape(source.shape)
    correction = inverse_series(rhs, left, transition)
    summed = correction.copy()
    for _ in range(order//2):
        term = np.tensordot(left, mean_push(correction, transition, innovations), axes=1)
        correction = inverse_series(term, left, transition)
        summed += correction
    err = summed-rhs-push(summed, transition, left) - np.tensordot(
        left, mean_push(summed, transition, innovations), axes=1)
    return summed, float(np.max(np.abs(err)))


@lru_cache(maxsize=32)
def stencils(dim, order):
    # Polarization at nonnegative integer directions, p(0)=0.
    keys, _ = powers(dim, order)
    dirs = np.array([np.bincount(key, minlength=dim)
                     for j in range(1, order+1) for key in powers(dim, j)[0]])
    lookup = {tuple(v): i for i, v in enumerate(dirs)}
    terms = []
    for flags in product((False, True), repeat=order):
        if not any(flags):
            continue
        sub = keys[:, flags]
        indices = [lookup[tuple(np.bincount(k, minlength=dim))] for k in sub]
        terms.append(((-1)**(order-sum(flags)), np.array(indices)))
    return dirs, terms


def polarize(values, dim, order):
    """Recover a real symmetric coefficient tensor from homogeneous directional values."""
    _, terms = stencils(dim, order)
    keys, _ = powers(dim, order)
    parts = sum(sgn*values[rows] for sgn, rows in terms) / factorial(order)
    t = np.empty((values.shape[1],)+(dim,)*order)
    for perm in permutations(range(order)):
        t[(slice(None), *keys[:, perm].T)] = parts.T
    return t


def even_scale(tensor):
    scale = np.arange(tensor.shape[1]) == tensor.shape[1]-1
    counts = np.zeros(tensor.shape[1:], dtype=np.uint8)
    for j in range(tensor.ndim-1):
        counts += scale.reshape((-1,)+(1,)*j)
    odd = (counts % 2 == 1)
    bad = float(np.max(abs(tensor[:, odd])))
    tensor[:, odd] = 0.
    return bad


def params(scale):
    require(scale in DESIGN['innovation_scales'], 'unregistered shock scale')
    return replace(Parameters(), shock_scales=(scale,)*4).validate()


class Frozen(LocalProjection):
    """The inherited choice and audit methods call the same policy at t and t+1."""

    def __init__(self, scale, base, widths, real, hedges):
        super().__init__(params(scale))
        self.base, self.widths = base, widths
        self.real, self.hedges = real, hedges
        self.dim = self.ns+1

    def predict(self, z):
        v = sum(polynomial(a, z, j) for j, a in enumerate(self.real, 1))
        dh = sum((polynomial(a, z, j) for j, a in enumerate(self.hedges, 1)), start=0.)
        return self.positive_anchor * (1+v), self.base[self.hslice]+dh

    def controls(self, flat, states, size=1.):
        states = np.atleast_2d(states)
        z = np.empty((len(states), self.dim), dtype=states.dtype)
        z[:, :-1] = (states-self.base)/self.widths
        z[:, -1] = size
        levels, h2 = self.predict(z)
        h2 = np.broadcast_to(h2, (len(states), 2))
        h = np.column_stack([h2, -h2.sum(axis=1)])
        return self.recover(states, levels, h)

    def projected(self, z):
        x = self.base + z[:, :-1]*self.widths
        size = z[:, -1]
        a = self.controls(None, x, size)
        nx = self.successors(x, a)
        # Only for computing the coefficients at scale zero. Audits use next_state unmodified.
        nx[:, :, :4] = (x[:, None, :4]*self.p.shock_persistence +
                        size[:, None, None]*self.eps[None, :, :]*self.p.shock_scales)
        f = self.controls(None, nx.reshape(-1, self.ns), np.repeat(size, len(self.eps)))
        future = {k: v.reshape(len(z), len(self.eps), *v.shape[1:]) for k, v in f.items()}
        return self.conditions(x, a, future, scaled=True).reshape(len(z), -1)

    def export(self, path):
        fields = {f'y{j}': val for j, val in enumerate(self.real, 1)}
        fields.update({f'h{j}': val for j, val in enumerate(self.hedges, 1)})
        with path.open('xb') as out:
            np.savez_compressed(out, scale=self.risk_scale, base=self.base, widths=self.widths, **fields)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            seq = lambda label: [d[f'{label}{j}'] for j in range(1, 6) if f'{label}{j}' in d]
            policy = cls(float(d['scale']), d['base'], d['widths'], seq('y'), seq('h'))
        require(len(policy.hedges) == len(policy.real)-1, 'incomplete series')
        require(policy.base.shape == policy.widths.shape == (policy.ns,) and
                np.all(policy.widths > 0), 'invalid coordinates')
        for stack, rows in ((policy.real, policy.npositive), (policy.hedges, 2)):
            for degree, c in enumerate(stack, 1):
                require(c.shape == (rows, len(powers(policy.dim, degree)[0])), 'coefficient dimensions')
        for a in [policy.base, policy.widths, *policy.real, *policy.hedges]:
            require(np.all(np.isfinite(a)), 'nonfinite coefficients')
            a.setflags(write=False)
        return policy


class Expansion:
    def __init__(self, scale=.001, radius=2., points=12):
        m = LocalProjection(params(scale))
        result = select_portfolio(m)
        sol = result['solution']
        sol_d, g = sol['derivatives'], sol['policy']
        self.b = sol_d['fy'] + (sol_d['fxp'] + sol_d['fyp'] @ g) @ sol_d['ty']
        self.d = sol_d['fyp']
        self.a = sol['transition']
        self.radius, self.points = radius, points
        self.keep = np.r_[np.arange(11), np.arange(13, m.nu)]
        # Interpolation coordinates only. A queue entry can vary much more than mature capital.
        self.unit = np.array([2., 2., 2., 2., 2., 2., 4., 45., 45., 45., 45.,
                              10., 8., 8., 2., 2., 1.5]) * (.001/scale)
        self.center = m.moving_center(result['coefficients'])
        g1 = np.column_stack([g*self.unit[None, :], np.zeros(m.npositive)])
        self.policy = Frozen(scale, self.center, m.scale*self.unit, [g1], [])
        self.innovations = np.zeros((len(m.eps), m.ns+1))
        self.innovations[:, :4] = m.eps*np.array(m.p.shock_scales)/self.policy.widths[:4]
        # Marginal settlement for a unit of h_I or h_D changes I or D wealth,
        # and reduces F wealth by clearing. Controls already use independent bonds.
        b = slice(m.bslice.start+1, m.bslice.stop)
        expo = -np.asarray(m.p.gamma)[:, None]*g[7:11, b]/m.scale[b][None, :]
        variance = result['pricing']['conditional_spot_variance']
        self.portfolio = (expo[2:] - expo[1])*variance/(scale**2*m.c0.spot)
        self.diag = []

    def transition(self):
        m = self.policy
        a = np.eye(m.dim)
        a[:-1, :-1] = self.a*self.unit[None, :]/self.unit[:, None]
        if m.hedges:
            a[m.hslice] = m.hedges[0] / m.widths[m.hslice, None]
        return a

    def coefficient(self, points, order, rows, batch=96):
        # Coefficients of analytic functions near zero via conjugate-paired Fourier samples.
        require(self.points % 2 == 0 and self.points > order, 'angular quadrature')
        n = self.points
        values = np.zeros((len(points), len(rows)))
        for start in range(0, len(points), batch):
            z = points[start:start+batch]
            for i in range(n//2+1):
                weight = 1 if i in [0,n//2] else 2
                t = self.radius*np.exp(2j*np.pi*i/n)
                ev = self.policy.projected(t*z)[:, rows]
                values[start:start+len(z)] += weight*(ev/t**order).real/n
        return values

    def extract(self, order, h=False):
        dim = self.policy.dim
        pts = stencils(dim, order)[0].astype(float)
        if h:
            # SDF pricing differences vanish identically with zero innovation variance.
            # Divide the homogeneous part by s^2, interpolating in s^2 when s=0.
            def observe(x):
                return self.coefficient(x, order+2, [11,12])/x[:, -1:]**2
            require(order <= 3, 's^2 interpolation for portfolio correction')
            zero = pts[:, -1] == 0.
            pts[zero, -1] = 1.
            values = observe(pts)
            if order > 1:
                pts[zero, -1] = 2.
                values[zero] = (4*values[zero]-observe(pts[zero]))/3
        else:
            values = self.coefficient(pts, order, self.keep)
        tensor = polarize(values, dim, order)
        parity = even_scale(tensor)
        return tensor, parity

    def extend(self):
        m = self.policy
        degree = len(m.real)+1
        require(2 <= degree <= 4, degree)
        rhs, parity = self.extract(degree)
        solved, gap = solve_coefficients(rhs, self.b, self.d, self.transition(), self.innovations)
        m.real.append(condense(solved))
        hs, hparity = self.extract(degree-1, h=True)
        slopes = -np.linalg.solve(self.portfolio, condense(hs))
        m.hedges.append(slopes)
        stat = dict(degree=degree, parity=parity, sylvester=gap, hedge_parity=hparity,
                    max_coef=float(np.max(abs(m.real[-1]))), max_hedge_coef=float(np.max(abs(slopes))))
        self.diag.append(stat)
        return stat


def at_scale(m, scale):
    """Exact substitution for the common shock scale in a frozen finite Taylor polynomial."""
    def resize(matrix, degree):
        keys, _ = powers(m.dim, degree)
        return matrix * (scale/m.risk_scale)**(keys == m.ns).sum(axis=1)
    return Frozen(scale, m.base.copy(), m.widths.copy(),
                  [resize(a, i) for i, a in enumerate(m.real, 1)],
                  [resize(a, i) for i, a in enumerate(m.hedges, 1)])


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    root = Path(__file__).resolve().parent
    shared = json.loads((root/'model_inputs.json').read_text(encoding='utf8'))['files']
    paths = [ROOT/key for key in shared if key.startswith('model/')]
    paths += [root/key for key in ('higher_order.py','higher_order_design.json','check_higher_order.py')]
    hashes = {x.relative_to(ROOT).as_posix(): hashlib.sha256(
        x.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for x in paths}
    for key in shared:
        if key.startswith('model/'):
            require(shared[key] == hashes[key], 'Model inputs changed: '+key)
    return hashes


def fit(folder):
    import platform
    import scipy
    hashes = source_hashes()
    folder.mkdir(exist_ok=False, parents=True)
    a = Expansion(DESIGN['primary_scale'])
    names = {}
    for order in range(2, 5):
        stat = a.extend()
        print(json.dumps(stat), flush=True)
        require(stat['sylvester'] < 1e-11 and max(stat['parity'], stat['hedge_parity']) < 1e-10,
                'coefficient computation failed')
    for s in DESIGN['innovation_scales']:
        policy = at_scale(a.policy, s)
        path = folder / ('policy_' + str(s) + '.npz')
        policy.export(path)
        saved = Frozen.load(path)
        require(all(np.array_equal(x,y) for x,y in zip([*policy.real,*policy.hedges],
                [*saved.real,*saved.hedges], strict=True)), 'round trip')
        names[str(s)] = dict(name=path.name, sha256=fingerprint(path))
    rec = dict(coefficients=a.diag, real_degree=4, portfolio_degree=3, widths=a.policy.widths.tolist(),
               circle_radius=a.radius, angles=a.points, sensitivity=a.portfolio.tolist(),
               sha256_lf=hashes, files=names, python=platform.python_version(), numpy=np.__version__,
               scipy=scipy.__version__, model_fit_to_data=False, adjusted_after_saving=False)
    (folder/'build.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n', encoding='utf8',newline='\n')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    fit(parser.parse_args().out)
