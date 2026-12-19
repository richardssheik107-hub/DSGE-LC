"""Linear certificates for conditional material-flow contributions to price covariance."""
from dataclasses import dataclass
import json

import numpy as np
from scipy.optimize import linprog

from .record import HERE, close, read, require

SCOPE = HERE / 'flow_sign_scope.json'
PLAN = read(SCOPE)
TOL = PLAN['tolerance_scaled']
COV_TOL = PLAN['covariance_tolerance']


@dataclass(frozen=True)
class Moment:
    """Linear map from monthly tonnes to contributions to the sample covariance."""
    logmean: np.ndarray
    changes: np.ndarray
    weight: np.ndarray
    slope: np.ndarray
    q_change: np.ndarray
    p_change: np.ndarray
    cov: float
    scale: float
    varq: float

    def direct(self, series):
        v = (np.diff(series) / self.logmean)[self.changes]
        x = self.p_change[self.changes]
        raw = float(np.cov(x, v, ddof=1)[0, 1])
        close(raw, float(self.slope @ series), COV_TOL)
        return raw


def moment(q, price, omit=None):
    q, price = map(lambda v: np.asarray(v, dtype=float), (q, price))
    n = len(q)
    require(q.shape == price.shape == (n,) and np.isfinite([q, price]).all()
            and min(q) > 0 and min(price) > 0, 'Aligned, positive observations')
    r = np.diff(q) / q[:-1]
    L = q[:-1] * np.divide(r, np.log1p(r), where=r != 0, out=np.ones_like(r))
    p, y = np.diff(np.log(price)), np.diff(np.log(q))
    require(np.max(abs(y - np.diff(q) / L)) <= 1.e-13, 'Logarithmic mean')
    idx = np.ones(n - 1, dtype=bool)
    if omit is not None:
        require(0 <= omit < n-1, 'Omit one existing change, never join gaps')
        idx[omit] = False
    x = p[idx]
    require(len(x) >= 2 and min(x.std(), y[idx].std()) > 0, 'Nondegenerate covariance')
    w = np.zeros(n-1)
    w[idx] = (x - x.mean()) / (len(x)-1)
    z = w / L
    b = np.r_[-z[0], z[:-1]-z[1:], z[-1]]
    c = np.cov(x, y[idx], ddof=1)
    m = Moment(L, idx, w, b, y, p, float(c[0, 1]),
               float((c[0, 0]*c[1, 1])**.5), float(c[1, 1]))
    close(m.cov, m.direct(q), COV_TOL)
    return m


def peak(x):
    return float(np.max(x, initial=0.))


def solve_lp(c, A, b, lower, upper):
    """Minimize c.x. Return a certified optimum or a strict separation proof for the box."""
    require(np.isfinite(c).all() and np.isfinite(A).all() and np.isfinite(b).all()
            and np.isfinite([lower, upper]).all() and np.all(lower <= upper)
            and lower.shape == upper.shape == c.shape and A.shape == (len(b), len(c)), 'LP dimensions')
    eps = PLAN['solver_feasibility']
    def solve(g, matrix, lo, hi):
        return linprog(g, A_ub=matrix, b_ub=b, bounds=np.column_stack((lo, hi)), method='highs',
                       options=dict(dual_feasibility_tolerance=eps, primal_feasibility_tolerance=eps))
    res = solve(c, A, lower, upper)
    phase1 = res.status == 2
    if phase1:
        # Relax only the inequality rows. The box itself is nonempty and fixed.
        c = np.r_[np.zeros_like(c), 1.]
        A = np.column_stack((A, -np.ones(len(b))))
        lower, upper = np.r_[lower, 0.], np.r_[upper, np.inf]
        res = solve(c, A, lower, upper)
    require(res.success, 'LP numerical failure: '+res.message)
    x = res.x
    y, l, u = res.ineqlin.marginals, res.lower.marginals, res.upper.marginals
    h = np.where(np.isfinite(upper), upper, 0.)
    dual = float(b@y + lower@l + h@u)
    primal = float(c@x)
    err = max(peak(A@x-b), peak(lower-x), peak(x-upper), peak(y), peak(-l), peak(u),
              peak(abs(c-A.T@y-l-u)), peak(abs((A@x-b)*y)),
              peak(abs((x-lower)*l)), peak(abs((x-h)*u)), abs(primal-dual))
    require(err <= TOL and np.isfinite([primal, dual, err]).all(), 'Primal, dual or complementary slackness')
    # Use a second box certificate independent of the solver's bound marginals.
    # With mu <= 0, inf_box c.x - mu.(A.x-b) is a lower bound, even if
    # c - A.T@mu is only approximately stationary. In phase I normalize
    # mu to sum to -1 and use the original finite box and zero costs.
    mu = np.minimum(y, 0.)
    if phase1:
        require(mu.sum() < 0, 'Empty certificate')
        mu = mu/(-mu.sum())
    k = len(c) - int(phase1)
    rem = c[:k] - A[:, :k].T @ mu
    weak = float(mu@b + np.minimum(rem*lower[:k], rem*upper[:k]).sum())
    err = max(err, abs(primal-weak))
    require(err <= TOL and np.isfinite(weak), 'Independent support-function certificate')
    if phase1:
        # Nonzero dual objective with zero costs on the original variables is impossible
        # at a feasible point. Extra slack has zero lower and upper multipliers.
        require(min(dual, weak) > TOL and max(abs(l[-1]), abs(u[-1]), abs(y.sum()+1)) <= TOL,
                'No strict infeasibility certificate')
    return dict(feasible=not phase1, primal=primal, dual=dual, weak=weak, error=err,
                x=x, cost=c, y=y, lower=l, upper=u)


def certificate(idx, name, record):
    def encode(v):
        return json.dumps(v.tolist(), separators=(',', ':'), allow_nan=False)
    return dict(id=idx, objective=name,
                **{k: encode(x) if isinstance(x, np.ndarray) else x for k,x in record.items()})


@dataclass(frozen=True)
class Panel:
    q: np.ndarray
    net: np.ndarray
    load: np.ndarray
    early: np.ndarray
    survey: np.ndarray
    pinned: np.ndarray
    survival: float

    def __post_init__(self):
        n = len(self.q)
        require(self.survey.shape == self.pinned.shape == (n+1,) and self.pinned.dtype == bool
                and all(x.shape == (n,) for x in (self.q, self.net, self.load, self.early)),
                'Physical calendar')
        require(np.isfinite(np.r_[self.q,self.net,self.load,self.early,self.survey]).all()
                and min(self.q)>0 and min(self.net)>0 and min(self.survey)>0 and min(self.load)>0
                and min(self.early)>=0 and min(self.load-self.early)>=-1e-10
                and 0 < self.survival <= 1, 'Physical support')


class Book:
    """Variables [shares of opening and n end stocks, n pre-fed shares, lambda, radius]."""
    def __init__(self, panel, bounds, cap=1., step=None, goal=None, constraints=()):
        self.data = p = panel
        n = len(p.q)
        require(0 <= bounds[0] <= bounds[1] <= 1 and 0 <= cap <= 1
                and (step is None or 0 <= step <= 1), 'Scenario support')
        self.vol = float(max(p.load))
        eye = np.eye(2*n+3)
        shares = eye[:n+1]
        stocks = shares*p.survey[:, None]
        W = np.vstack([eye[n+1:2*n+1]*p.early[:, None], np.zeros(len(eye))])
        self.lo = np.zeros(len(eye))
        self.hi = np.ones(len(eye))
        self.hi[:n+1] = np.where(p.pinned, 0., cap)
        self.lo[-2], self.hi[-2] = bounds
        self.goal = goal
        self.cap, self.step = cap, step
        inventory = stocks[1:] - p.survival*stocks[:-1]
        minus_net = -p.net[:, None]*eye[-2]
        timing = np.diff(W, axis=0)
        self.effects = dict(inventory=inventory, minus_net=minus_net, use=-inventory-minus_net,
                            timing=timing, other=-inventory-minus_net-timing)
        self.constants = dict(inventory=0, minus_net=0, timing=0, use=p.q, other=p.q-p.load)
        # Timing and inventory are distinct. A pre-fed batch can never be sold again.
        A = [-self.effects['other']/self.vol]
        b = [(p.q-p.load)/self.vol]
        diff = np.diff(shares, axis=0)
        if step is not None:
            A.extend((diff, -diff))
            b.extend((np.full(n, step), np.full(n, step)))
        self.radius = 1.
        if goal is not None:
            self.radius = float(max(p.survey)) if goal == 'tonnes' else 1.
            B = {'share': shares, 'step': np.vstack([diff, -diff]), 'tonnes': stocks/self.radius}[goal]
            A.append(B-eye[-1])
            b.append(np.zeros(len(B)))
        self.constraints = constraints
        for obs, part in constraints:
            # Either inventory >= observed covariance, or use <= 0, for this same path.
            z = obs.slope/obs.scale
            if part == 'nonstock':
                A.append((-z@inventory)[None, :])
            else:
                require(part == 'use', 'Unknown target')
                A.append((z@self.effects['use'])[None, :])
            b.append(np.array([-obs.cov/obs.scale]))
        self.A, self.b = np.vstack(A), np.concatenate(b)

    def solve(self, weights):
        return solve_lp(weights, self.A, self.b, self.lo, self.hi)

    def direct(self, x, obs):
        p = self.data
        n = len(p.q)
        shares = x[:n+1]
        I = p.survey * shares
        W = np.r_[p.early*x[n+1:2*n+1], 0.]
        trade = x[-2]*p.net
        S = I[1:]-p.survival*I[:-1]
        use = p.q+trade-S
        timing = W[1:]-W[:-1]
        rest = use-p.load-timing
        err = max(peak(-rest), peak(-W), peak(W[:-1]-p.early), peak(-I),
                  peak(I-np.where(p.pinned, 0., self.cap*p.survey))) / self.vol
        if self.step is not None:
            err = max(err, peak(abs(np.diff(shares))-self.step))
        if self.goal is not None:
            radius = {'share': peak(shares), 'step': peak(abs(np.diff(shares))),
                      'tonnes': peak(I)/self.radius}[self.goal]
            close(radius, x[-1], TOL)
        require(err < TOL, 'Replayed volume, prices, shares or timing')
        for probe, key in self.constraints:
            target = use if key == 'use' else p.q-S
            require(probe.direct(target) <= TOL*probe.scale, 'Omission test')
        out = dict(use=use, minus_net=-trade, inventory=S, timing=timing, other=rest)
        held = {k: obs.direct(v) for k,v in out.items()}
        for k,series in out.items():
            require(peak(abs(series-self.constants[k]-self.effects[k]@x)) <= TOL*self.vol,
                    'Direct physical flows vs matrix')
        close(sum(held[k] for k in ('use','minus_net','inventory')), obs.cov, COV_TOL)
        close(held['use'], obs.direct(p.load)+held['timing']+held['other'], COV_TOL)
        require(peak(abs(obs.q_change-(np.diff(use)-np.diff(trade)+np.diff(S))/obs.logmean)) < TOL,
                'Per-change reconstruction')
        return held
