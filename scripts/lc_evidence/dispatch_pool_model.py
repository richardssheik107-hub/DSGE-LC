"""#803. Same-grade joint use in the interior of an installed #607 BOTH tree."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import dispatch_model, live_continuation, live_credit, live_tree
from .record import require


FILES = list(dict.fromkeys([*dispatch_model.FILES, *live_continuation.FILES, *live_credit.FILES,
                            Path(__file__).resolve()]))
K = live_tree.K


class Pool:
    """Wrap the buyer technology and margins while retaining the D tree layout."""

    ns, nu = 27, 32
    block = live_tree.Tree.block
    eliminate = live_tree.Tree.eliminate
    trial = live_tree.Tree.trial
    init = live_tree.Tree.init
    measure = live_continuation.Continuation.measure
    correct = live_continuation.Continuation.correct

    # Only model metadata are shared. No allocation or solve method falls
    # through to the legacy tree by attribute lookup.
    _META = frozenset(('clock', 'mode', 'closure', 'n', 'ix', 'extra', 'id', 'adjust', 'fixed',
                       'consumption', 'prob', 'h', 'center', 'volume', 'unit'))

    def __init__(self, core, alpha):
        require(isinstance(alpha, (int, float, np.integer, np.floating)) and
                not isinstance(alpha, (bool, np.bool_)) and 0. <= alpha <= 1.,
                'Finite technology weight between zero and one')
        m = core.m
        require((core.ns, core.nu, m.ns, m.nu) == (27, 32, 27, 26) and
                core.clock is m and not core.extra and
                (core.ix, core.mode, core.lam, core.closure, core.consumption) ==
                (1, 'near', 1., 'worker', 9) and
                m.loss == m.p.inventory_survival == .99 and m.e == m.late == .25 and m.tau == .5 and
                getattr(m, 'pickup_r', None) == .09375 and m.flex_k == m.u > 0. and m.title_excluded == 0. and
                np.array_equal(core.prob, np.full(K, 1./K)) and
                np.array_equal(m.prob, np.full(2*K, 1./(2*K))),
                'Original full-weight #607 BOTH tree')
        p = m.p
        require(min(p.alpha_s, p.alpha_c, p.labor_share, p.ab, p.fixed_factor, p.a0, p.al) > 0. and
                np.isfinite([p.alpha_s, p.alpha_c, p.labor_share, p.ab, p.fixed_factor,
                             p.phi, p.a0, p.al]).all(),
                'Finite positive production shares, scales and productivities')
        require(core.s.shape == (self.ns,) and np.isrealobj(core.s) and np.isfinite(core.s).all(),
                'Original real opening state')
        self.core = core
        self.m = m
        self.s = core.s.copy()
        self.trace = []
        self._alpha = float(alpha)
        self._solo_f = (1.-self.alpha)*p.alpha_s
        self._solo_l = (1.-self.alpha)*p.alpha_c
        material_share = p.alpha_s+p.alpha_c
        self._common = self.alpha*material_share
        unit = (p.alpha_s/material_share)**p.alpha_s * (p.alpha_c/material_share)**p.alpha_c
        self._technology = p.ab*p.fixed_factor**p.phi*unit**self.alpha

    def __getattr__(self, name):
        if name in self._META:
            return getattr(self.core, name)
        raise AttributeError(name)

    @property
    def alpha(self):
        return self._alpha

    @property
    def lam(self):
        return self.core.lam

    def start(self, x):
        return self.core.start(x)

    def allocation(self, x, v):
        """Recover a new buyer allocation and move only the resulting cash differences."""
        n = len(x)
        require(n > 0 and x.shape == (n, self.ns) and v.shape == (n, self.nu) and
                np.isfinite(x).all() and np.isfinite(v).all(),
                'One finite state and control row per node')
        dtype = np.result_type(x, v)
        z = self.core.allocation(x.astype(dtype, copy=False), v.astype(dtype, copy=False))
        m, p = self.m, self.m.p
        f, L, price = z['ds'], z['picked'], z['flex_price']
        wage, bond = z['w'], z['bond_price']
        require(all(np.isfinite(y).all() and (y.real > 0.).all()
                    for y in (f, L, price, wage, bond)),
                'Interior flexible receipts, pickups, wages and prices')
        material = f+L
        flex_slope = self._solo_f/f+self._common/material
        pickup_slope = self._solo_l/L+self._common/material
        old_revenue = z['pb']*z['yb']
        if self.alpha == 0.:
            # Preserve the complete submitted D allocation, including its rounding.
            return dict(z, pool_use=material, pool_marginal_f=old_revenue*flex_slope,
                        pool_marginal_l=old_revenue*pickup_slope)

        revenue = price/flex_slope
        nd = p.labor_share*revenue/wage
        yb = self._technology*nd**p.labor_share*f**self._solo_f*L**self._solo_l*material**self._common
        pb = revenue/yb
        output = yb*pb**p.epsilon/z['omega']
        y0 = (1.-z['omega'])*z['p0']**(-p.epsilon)*output
        n0 = y0/p.a0
        nw = nd+n0+z['q']/p.al

        worker = wage*(nw-z['nw'])/bond
        buyer = (revenue-old_revenue-wage*(nd-z['nd']))/bond
        next_bonds = z['next_bonds'].astype(np.result_type(z['next_bonds'], worker, buyer), copy=True)
        next_bonds[:, 0] += worker
        next_bonds[:, 2] += buyer
        next_bonds[:, 3] -= worker+buyer
        marginal = revenue*pickup_slope
        shadow = z['shadow_due']+p.beta*m.loss*m.pickup_r/m.late*marginal
        return dict(z, nd=nd, nw=nw, n0=n0, yb=yb, pb=pb, output=output, y0=y0,
                    next_bonds=next_bonds, raw_bond_sum=z['raw_bond_sum']+worker+buyer,
                    queue_shadow=shadow, pool_use=material, pool_marginal_f=revenue*flex_slope,
                    pool_marginal_l=marginal)

    def order_rows(self, x, z, future, scaled=True):
        """Rows 5 and 20 on a flattened retained-eight or native-sixteen support."""
        m, p = self.m, self.m.p
        n = len(x)
        count = len(future['pool_marginal_l'])
        require(n > 0 and count in (n*K, n*2*K), 'Original conditional support')
        width = count//n
        probabilities = self.prob if width == K else m.prob
        cons = future['consumption'].reshape(n, width, 4)[:, :, 2]
        discount = p.beta*probabilities*(z['consumption'][:, None, 2]/cons)**p.gamma[2]

        marginal = future['pool_marginal_l'].reshape(n, width)
        point = future['point_price'].reshape(n, width)
        queue = future['queue_shadow'].reshape(n, width)
        order = future['c'].reshape(n, width)
        deferred = m.loss*m.pickup_r/m.late
        income = (1.+deferred)*marginal-(1.-m.e)*point
        continuation = (m.late*queue+p.adjustment_c*(order-z['c'][:, None])
                        -(m.pickup_r+(1.-m.late)*deferred)*marginal-m.pickup_r*p.storage_linear)
        e5 = p.adjustment_c*(z['c']-x[:, 5])-(1.-m.late)*z['queue_shadow']
        e5 -= np.sum(discount*continuation, axis=1)
        e20 = z['queue_shadow']+m.e/m.loss*z['advance_price']-np.sum(discount*income, axis=1)
        if scaled:
            e5, e20 = e5/m.c0.spot, e20/m.pref
        return e5, e20

    def equations(self, x, z, future, scaled=True):
        """Pass through the installed seller, near-position and credit equations."""
        native = self.core.equations(x, z, future, scaled)
        if self.alpha == 0.:
            return native
        e5, e20 = self.order_rows(x, z, future, scaled)
        revised = native.astype(np.result_type(native, e5, e20), copy=True)
        revised[:, 5], revised[:, 20] = e5, e20
        return revised

    def residual(self, x, v, child=None, scaled=True):
        dtype = np.result_type(x, v) if child is None else np.result_type(x, v, child)
        x, v = x.astype(dtype, copy=False), v.astype(dtype, copy=False)
        if self.alpha == 0.:
            return self.core.residual(x, v, child, scaled)
        z = self.allocation(x, v)
        if child is not None:
            y = self.move(x, z).reshape(-1, self.ns)
            future = self.allocation(y, child.reshape(-1, self.nu))
            return self.equations(x, z, future, scaled)

        m, p = self.m, self.m.p
        # Start from the original target before applying the D debt floor.
        target = self.core.inner(x, v, None, scaled)
        index = (1.-z['omega'])*z['p0']**(1.-p.epsilon)+z['omega']*z['pb']**(1.-p.epsilon)-1.
        labor = z['w']-p.labor_weight*z['nw']**p.labor_elasticity_power*z['consumption'][:, 0]**p.gamma[0]
        clearing = z['raw_bond_sum']
        if scaled:
            labor, clearing = labor/m.c0.wage, clearing/m.c0.output
        slack = z['next_bonds'][:, 2]-p.debt_floors[2]
        revised = target.astype(np.result_type(target, index, labor, clearing, slack), copy=True)
        revised[:, :3] = np.column_stack((index, labor, clearing))
        row = self.consumption
        revised[:, row] = live_credit.cap(revised[:, row], slack, m.c0.output)
        return revised

    def move(self, x, z):
        # The legacy successor array takes its dtype from x. Preserve a
        # control-only perturbation through the cash and supply transitions.
        dtype = np.result_type(x, z['next_bonds'], z['q'])
        return self.core.move(x.astype(dtype, copy=False), z)

    def state(self, v):
        x = [self.s[None].copy()]
        for controls in v[:-1]:
            x.append(self.move(x[-1], self.allocation(x[-1], controls)).reshape(-1, self.ns))
        return x


@contextmanager
def installed(core, alpha):
    """Expose an independent wrapper inside the original BOTH installation."""
    yield Pool(core, alpha)
