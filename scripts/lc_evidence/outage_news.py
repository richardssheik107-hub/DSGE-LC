"""Known temporary availability paths around the interior three-plant equilibrium.

Time zero is the date of first information. d = -log(availability). Positive d
raises operating and switching costs. It does not destroy installed capacity,
impose an output path, enter the commodity input price, or change innovations.
"""
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from model.dsge.linear_re import complex_jacobian
from . import plant_decision as pd
from .record import require

FILES = list(dict.fromkeys([*pd.FILES, Path(__file__).resolve()]))
ROUTES = pd.LABELS
OBS = ['spot', 'forward', 'q', 'inv', 'physical', 'earmarked', 'client', 'c', 'due', 'j',
       'planned', 'capacity', 'active', 'q_sc', 'q_mica', 'q_salt', 'a_sc', 'a_mica', 'a_salt',
       'toll', 'own', 'ds', 'physical_delivery', 'unassigned', 'committed_own', 'batch_new',
       'point_price', 'advance_price', 'bond_price', 'w', 'output', 'fee']
NAMES = [*OBS, 'basis']


def disruption(m, x, y, h, d):
    """Recover original controls, then add the change in the resource bill.

    d (rows x routes) is a dated exogenous signal, including in next-period
    decisions. Each a_j is measured in fleet-equivalent hours. Route weights
    multiply costs and K derivatives but divide out of each hours FOC.
    """
    require(d.shape == (len(x), 3) and x.shape == (len(d), m.ns)
            and y.shape == (len(x), m.npositive) and h.shape == d.shape, 'Path dimensions')
    dtype = np.result_type(x, y, h, d, float)
    z = m.recover(x.astype(dtype, copy=False), y.astype(dtype, copy=False), h)
    a, prev, k = y[:, 19:22], x[:, 20:23], z['capacity'][:, None]
    ratio = a / k
    dm = (a - prev) / k
    # Differences from the benchmark. expm1 avoids subtracting two close bills.
    op = m.cscale * ratio**m.eta / m.eta * np.expm1((m.eta - 1) * d)
    sw = .5 * m.chi * dm**2 * np.expm1(d)
    bill = k[:, 0] * ((op + sw) @ m.shares)
    rent = ((m.eta - 1) * op + sw) @ m.shares
    changing = m.chi * dm * np.expm1(d)
    entry = m.eta * op / ratio + changing
    for j, key in enumerate(ROUTES):
        z['entry_' + key] += entry[:, j]
        z['change_' + key] += changing[:, j]
    # Activation aliases the first line in Plants.recover.
    z['activation'], z['changing'] = z['entry_sc'], z['change_sc']
    for key in ('line_expense', 'cq', 'dispatch_cost'):
        z[key] += bill
    for key in ('delta_rent', 'dispatch_rent'):
        z[key] += rent
    flow = bill / z['bond_price']
    z['next_bonds'][:, 1] -= flow
    z['next_bonds'][:, 3] += flow
    z['raw_bond_sum'] -= flow
    return z


def observables(z):
    v = np.log(np.column_stack([z[k] for k in OBS]))
    return np.column_stack((v, v[:, 1] - v[:, 0]))


def shock(route, lead, duration, horizon):
    require(route in ROUTES and 0 <= lead and duration >= 1 and lead + duration <= horizon,
            'Availability path must end by the terminal date')
    result = np.zeros((horizon + 1, 3))
    result[lead:lead + duration, ROUTES.index(route)] = 1.
    return result


class News:
    """Solve local RE once. Add a temporary deterministic forcing, known at t=0."""

    def __init__(self, name):
        self.name = name
        m = self.m = pd.Plants(name)
        sol, check = pd.ms.policy(m)
        self.check = check
        require(m.ns == 23 and m.npositive == 22 and m.nu == 24 and m.interior and
                not m.notice and not m.delayed and m.branch_count == 16, 'Interior dimensions')
        self.keep = np.r_[0:11, 13:m.nu]
        self.center = m.center.copy()
        self.center[m.hslice] = sol['holdings'][:2]
        self.hedge = sol['holdings'].copy()
        self.G = sol['policy']
        self.T = sol['transition']
        self.J = dict(sol['derivatives'])
        self.width = m.ns + m.npositive
        self.J.update(self.differentials())
        j = self.J
        self.H = j['fxp'] + j['fyp'] @ self.G
        self.L = j['fy'] + self.H @ j['ty']
        check['condition'] = float(np.linalg.cond(self.L))
        self.J['release'] = -np.linalg.solve(self.L, j['fd'] + self.H @ j['td'])
        self.J['lag'] = -np.linalg.solve(self.L, j['fdp'])
        self.J['forecast'] = -np.linalg.solve(self.L, j['fyp'])
        self.anchor = self.decode(np.zeros((1, self.width)), np.zeros((1, 3)))[1]
        self.origin = observables(self.anchor)[0]
        self.factors = {}

    def decode(self, v, d):
        m = self.m
        x = self.center + m.scale * v[:, :m.ns]
        y = m.positive_anchor * np.exp(v[:, m.ns:])
        a = disruption(m, x, y, np.broadcast_to(self.hedge, (len(x), 3)), d)
        return x, a

    def conditions(self, x, z, scaled=True):
        """Conditional mean tangent / auxiliary perfect-foresight path only."""
        today = {k: a[:-1] for k, a in z.items()}
        after = {k: a[1:, None] for k, a in z.items()}
        s = self.m.conditions(x[:-1], today, after, scaled, probabilities=np.ones(1))
        return s.reshape(len(x)-1, self.m.nu)

    def transition(self, x, z):
        m = self.m
        future = np.einsum('i,nij->nj', m.prob, m.successors(x, z))
        return (future - self.center) / m.scale

    def differentials(self):
        """Current and successor effects holding all states and decisions fixed."""
        m = self.m
        def dated(v):
            x, z = self.decode(np.zeros((2, self.width), dtype=v.dtype), v.reshape(2, 3))
            return np.r_[self.conditions(x, z)[0, self.keep], self.transition(x, z)[0]]
        j = complex_jacobian(dated, np.zeros(6))
        require(np.max(abs(j[m.npositive:, 3:])) < 1.e-12, 'Future cost in current budget')
        def reported(v):
            return observables(self.decode(v[None, :-3], v[None, -3:])[1])[0]
        obs = complex_jacobian(reported, np.zeros(self.width + 3))
        return dict(fd=j[:m.npositive, :3], fdp=j[:m.npositive, 3:],
                    td=j[m.npositive:, :3], obs=obs)

    def linear(self, d):
        """Known path, optimal decisions y_t = G x_t + b_t, b_terminal=0."""
        require(d.ndim == 2 and d.shape[1] == 3 and len(d) > 1 and np.isfinite(d).all()
                and np.all(d[-1] == 0), 'Invalid terminal path')
        m, j = self.m, self.J
        v = np.zeros((len(d), self.width))
        x, y = v[:, :m.ns], v[:, m.ns:]
        b = np.zeros_like(y)
        for t in reversed(range(len(d) - 1)):
            b[t] = j['release'] @ d[t] + j['lag'] @ d[t+1] + j['forecast'] @ b[t+1]
        for t in range(len(d) - 1):
            y[t] = self.G @ x[t] + b[t]
            x[t+1] = self.T @ x[t] + j['ty'] @ b[t] + j['td'] @ d[t]
        y[-1] = self.G @ x[-1]
        observed = np.column_stack((v, d)) @ j['obs'].T
        return v, observed

    def innovations(self, horizon):
        """Responses for the four original innovations. Zero availability shock."""
        m = self.m
        states = np.eye(m.ns, 4) * (np.array(m.p.shock_scales) / m.scale[:4])
        mapping = self.J['obs'][:, :-3] @ np.vstack((np.eye(m.ns), self.G))
        output = []
        for _ in range(horizon + 1):
            output.append(mapping @ states)
            states = self.T @ states
        return np.array(output)

    def factor(self, terminal):
        """Independent block system in all x_t and y_t, with x_0 fixed and y_H=G x_H."""
        if terminal not in self.factors:
            m, j = self.m, self.J
            size, dim = terminal + 1, self.width
            above = np.zeros((dim, dim))
            below = np.zeros_like(above)
            above[m.ns:] = np.column_stack((j['fxp'], j['fyp']))
            below[:m.ns] = -np.column_stack((j['tx'], j['ty']))
            current = np.eye(dim)
            current[m.ns:] = np.column_stack((j['fx'], j['fy']))
            block = sparse.kron(sparse.eye(size), current, format='lil')
            block[-m.npositive:, -dim:] = np.column_stack((-self.G, np.eye(m.npositive)))
            block = block.tocsc()
            for k, diag in ((1, above), (-1, below)):
                diag_set = sparse.diags([np.ones(terminal)], [k], shape=(size, size))
                block += sparse.kron(diag_set, diag, format='csc')
            self.factors[terminal] = splu(block)
        return self.factors[terminal]

    def stacked(self, d):
        m, j = self.m, self.J
        rhs = np.zeros((len(d), self.width))
        rhs[1:, :m.ns] = d[:-1] @ j['td'].T
        rhs[:-1, m.ns:] = -d[:-1] @ j['fd'].T - d[1:] @ j['fdp'].T
        return self.factor(len(d)-1).solve(rhs.ravel()).reshape(rhs.shape)

    def residual(self, v, d):
        """Auxiliary nonlinear deterministic equations, with linear terminal policy."""
        x, z = self.decode(v, d)
        s, m = np.zeros_like(v), self.m
        s[0, :m.ns] = v[0, :m.ns]
        s[1:, :m.ns] = v[1:, :m.ns] - self.transition(x, z)[:-1]
        s[:-1, m.ns:] = self.conditions(x, z)[:, self.keep]
        s[-1, m.ns:] = v[-1, m.ns:] - self.G @ v[-1, :m.ns]
        return s

    def boundary(self, d, limit=30):
        """Fixed-Jacobian solve. No dates excluded, resized or clipped."""
        require(np.all(d[-1] == 0), 'Terminal loss')
        v = np.zeros((len(d), self.width))
        factor = self.factor(len(d)-1)
        for it in range(limit + 1):
            f = self.residual(v, d)
            err = float(np.max(abs(f)))
            require(np.isfinite(err), 'Nonfinite equations')
            if err < 5.e-11:
                return v, it, err
            v -= factor.solve(f.ravel()).reshape(f.shape)
        raise ValueError(f'Boundary residual {err}')
