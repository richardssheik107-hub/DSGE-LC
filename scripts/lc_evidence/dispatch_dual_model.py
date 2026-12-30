"""Two usage-specific balances on an installed D tree. Receipts stay on their original invoices."""
from pathlib import Path

import numpy as np

from . import dispatch_buffer_model as prior, live_credit
from .record import ROOT, require, read

REG = ROOT/'references/lc_evidence_dispatch_dual_model_20261230.json'
SPEC = read(REG)
FILES = list(dict.fromkeys([*prior.FILES, REG, Path(__file__).resolve()]))


def extend(layers):
    return [np.pad(y, ((0, 0), (0, 2))) for y in layers]


def exposure(p, price, use):
    """Two material marginal products in final-good units. Axis order: flex, contract."""
    d, x = use[..., 0], use[..., 1]
    return np.stack((price, price*(p.alpha_c/p.alpha_s)*d/x), axis=-1)


def hold(p, end):
    total = end.sum(axis=-1)
    return (p.storage_linear+.5*p.storage_quadratic*total)*total


class Dual(prior.Buffer):
    """Dedicated-use endpoint. Two additional balances, no separate customer-owned wealth."""
    ns, nu = 29, 34

    def __init__(self, core, level=1.):
        super().__init__(core)
        p = self.m.p
        require(0. <= level <= 1. and (p.inventory_survival, p.storage_linear,
                p.storage_quadratic) == (SPEC['survival'], SPEC['linear'], SPEC['quadratic'])
                and SPEC['order'] == ['flex', 'contract'] and
                SPEC['terminal'] == SPEC['opening'] == [0, 0], 'Registered balances and cost')
        self.level = level
        self.s = np.r_[core.s, 0., 0.]
        self.ix, self.mode, self.closure, self.extra = core.ix, core.mode, core.closure, core.extra
        self.unit, self.volume = core.unit, core.volume

    def allocation(self, x, v):
        n = len(x)
        require(n and x.shape == (n, 29) and v.shape == (n, 34)
                and np.isfinite(x).all() and np.isfinite(v).all(), 'Two finite balance coordinates')
        dtype = np.result_type(x, v, float)
        z = self.core.allocation(x[:, :27].astype(dtype, copy=False), v[:, :32].astype(dtype, copy=False))
        m, p = self.m, self.m.p
        begin, end = x[:, 27:], m.qref*v[:, 32:]
        receipts = np.column_stack((z['ds'], z['picked']))
        add = self.delta*begin-end
        use = receipts+add
        price = z['flex_price']
        require(all(np.isfinite(a).all() and (a.real > 0.).all()
                    for a in (receipts, use, price, z['bond_price'], z['w'])),
                'Positive receipts, uses and static prices')
        # Reconstruct eliminated choices analytically. At zero balances all
        # changes vanish. ds and picked retain physical rather than usage units.
        rf, rc = (use/receipts).T
        volume = rf**(p.labor_share+p.alpha_s)*rc**p.alpha_c
        relative_price = rf/volume
        final = volume*relative_price**p.epsilon
        change = price*add[:, 0]/p.alpha_s
        dn = p.labor_share*change/z['w']
        dw = dn+z['n0']*(final-1.)
        bill = hold(p, end)
        worker = z['w']*dw/z['bond_price']
        buyer = (change-z['w']*dn-bill)/z['bond_price']
        bonds = z['next_bonds'].copy()
        bonds[:, 0] += worker
        bonds[:, 2] += buyer
        bonds[:, 3] -= worker+buyer
        mu = exposure(p, price, use)
        shadow = z['shadow_due']+p.beta*m.loss*m.pickup_r/m.late*mu[:, 1]
        return dict(z, next_bonds=bonds, raw_bond_sum=z['raw_bond_sum']+worker+buyer,
                    nd=z['nd']+dn, n0=z['n0']*final, nw=z['nw']+dw,
                    yb=z['yb']*volume, pb=z['pb']*relative_price, queue_shadow=shadow,
                    output=z['output']*final, y0=z['y0']*final,
                    buyer_open=begin, buyer_stock=end, buyer_use=use, buyer_fee=bill, buyer_value=mu)

    def native(self, x, z):
        dtype = np.result_type(x, z['next_bonds'], z['buyer_stock'])
        old = self.m.successors(x[:, :27].astype(dtype, copy=False), z)
        require(old.shape == (len(x), 16, 27), 'Original sixteen native successors')
        new = np.broadcast_to(z['buyer_stock'][:, None, :], (*old.shape[:2], 2))
        return np.concatenate((old, new), axis=2)

    def move(self, x, z):
        return self.native(x, z)[:, 1::2]

    def weights(self, z, future):
        p, n = self.m.p, len(z['spot'])
        later = future['consumption'].reshape(n, -1, 4)[:, :, 2]
        now = z['consumption'][:, 2, None]
        k = later.shape[1]
        require(k in (8, 16) and (later.real > 0.).all() and (now.real > 0.).all(),
                'Positive consumption on the full conditional support')
        return (self.prob if k == 8 else self.m.prob)*p.beta*(now/later)**p.gamma[2]

    def raw_gap(self, z, future):
        p = self.m.p
        prob = self.weights(z, future)
        carry = (prob[:, :, None]*future['buyer_value'].reshape(*prob.shape, 2)).sum(1)
        cost = p.storage_linear+p.storage_quadratic*z['buyer_stock'].sum(1)
        return z['buyer_value']+cost[:, None]-self.delta*carry

    def equations(self, x, z, future, scaled=True):
        # Both dynamic order rows price marginal delivery via marginal USE.
        # Never replace physically dispatched quantities in the upstream equations.
        m, p, n = self.m, self.m.p, len(x)
        out = self.core.equations(x[:, :27], z, future, scaled)
        legacy = p.alpha_c*future['pb']*future['yb']/future['picked']
        delta = future['buyer_value'][:, 1]-legacy
        correction = (self.weights(z, future)*delta.reshape(n, 8)).sum(1)
        older = m.loss*m.pickup_r/m.late
        out[:, 5] += (m.pickup_r+(1.-m.late)*older)*correction/(m.c0.spot if scaled else 1.)
        out[:, 20] -= (1.+older)*correction/(m.pref if scaled else 1.)
        q, g = z['buyer_stock'], self.raw_gap(z, future)
        # For continuation only, fade the zero-stock constraint into the
        # projected KKT. Intermediate levels never qualify as a solution.
        active = q.real/m.qref >= g.real/m.pref
        lhs, rhs = (q/m.qref, g/m.pref) if scaled else (q, g)
        if self.level == 1.:
            rows = np.where(active, rhs, lhs)
        elif self.level == 0.:
            rows = lhs
        else:
            mixed = (1.-self.level)*q/m.qref+self.level*g/m.pref
            rows = np.where(active, mixed if scaled else mixed*m.pref, lhs)
        return np.column_stack((out, rows))

    def residual(self, x, v, child=None, scaled=True):
        z = self.allocation(x, v)
        if child is not None:
            y = self.move(x, z).reshape(-1, self.ns)
            return self.equations(x, z, self.allocation(y, child.reshape(-1, self.nu)), scaled)
        # Both incoming balances are used on the inherited worker terminal.
        base = self.core.inner(x[:, :27], v[:, :32], None, scaled)
        m, p = self.m, self.m.p
        idx = (1.-z['omega'])*z['p0']**(1.-p.epsilon)+z['omega']*z['pb']**(1.-p.epsilon)-1.
        wage = z['w']-p.labor_weight*z['nw']**p.labor_elasticity_power*z['consumption'][:, 0]**p.gamma[0]
        cash = z['raw_bond_sum']
        if scaled:
            wage, cash = wage/m.c0.wage, cash/m.c0.output
        base = base.astype(np.result_type(base, idx, wage, cash), copy=True)
        base[:, :3] = np.column_stack((idx, wage, cash))
        r = self.core.consumption
        slack = z['next_bonds'][:, 2]-p.debt_floors[2]
        base[:, r] = live_credit.cap(base[:, r], slack, m.c0.output)
        return np.column_stack((base, v[:, 32:] if scaled else z['buyer_stock']))

    def measure(self, x, v):
        # Parent measure uses normalized leaf controls on the last two rows.
        # Re-evaluate the actual terminal equations in original units as well.
        result = super().measure(x, v)
        leaf = self.residual(x[-1], v[-1], scaled=False)
        require(np.isfinite(leaf).all(), 'Finite terminal raw rows')
        result['raw'][-1] = float(np.max(np.abs(leaf)))
        result['limit'] = max(*result['raw'], *result['score'])
        result['merit'] = max(result['merit'], result['limit'])
        return result
