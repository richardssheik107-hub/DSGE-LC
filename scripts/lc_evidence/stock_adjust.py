"""76. Inventory-target adjustment as an isolated alternative to O114.

The end-of-month target I (prior to next month's physical loss) is a
decision. Changing it in either direction consumes final goods. Calibration,
all shocks, technology, contract quantities and locked stocks are untouched.
"""
import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import operating_jets as jets
from .record import require

sr = jets.sr
FILES = list(dict.fromkeys([*jets.FILES, Path(__file__).resolve()]))
FACTORS = (0., 1/64, 1/16, .25, 1., 4., 16., 64., 256.)
MAIN = 1.


class Adjustment(sr.Starts):
    def __init__(self, factor):
        require(factor in FACTORS, 'Unregistered inventory factor')
        super().__init__(jets.CASE)
        require(self.interior and self.ns == 21 and self.nu == 22, 'Interior O114 only')
        self.factor = float(factor)
        self.kI = self.factor * self.c0.spot / self.c0.q

    def recover(self, x, y, h):
        z = super().recover(x, y, h)
        change = z['inv'] - x[:, 18]
        cost = .5 * self.kI * change**2
        fee = cost / z['bond_price']
        z['next_bonds'][:, 1] -= fee
        # F is residual bond supply. Its own budget is checked, not subsidised.
        z['next_bonds'][:, 3] += fee
        z['raw_bond_sum'] -= fee
        z.update(adjustment=cost, adjust_deriv=self.kI * change)
        return z

    def conditions(self, x, a, f, scaled=True, probabilities=None):
        v = super().conditions(x, a, f, scaled, probabilities).reshape(len(x), self.nu)
        prob = self.prob if probabilities is None else probabilities
        w = self.p.beta * prob * (f['consumption'][:, :, 1] / a['consumption'][:, None, 1])**(-self.p.gamma[1])
        marginal = a['adjust_deriv'] - np.sum(w * f['adjust_deriv'], axis=1)
        v[:, 19] += marginal / (self.pref if scaled else 1.)
        return v.ravel()


def engine(factor=MAIN):
    """Instantiate a private copy of the existing high-order recursion."""
    require(factor in FACTORS, 'Inventory factor')
    spec = importlib.util.spec_from_file_location(__package__+'._adjust_engine', jets.__file__)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    obj.CASE = dict(jets.CASE, inventory_factor=float(factor))
    obj.FILES = FILES
    obj.sr = SimpleNamespace(Starts=lambda case: Adjustment(case['inventory_factor']))
    original_terms = obj.state_terms
    original_controls = obj.next_controls
    require(obj.KEEP[14] == 18 and obj.KEEP[11] == 12, 'Reduced coordinates')

    def terms(m, n, price_only=False):
        ctx = original_terms(m, n)
        inherited_target = m.base[18] + obj.js.variables(n)[14] * m.widths[18]
        change = ctx['goods'] - inherited_target
        require(abs(change.v[0]) < 1e-10, 'Nonzero change at anchor')
        change.v[0] = 0.
        bond = m.positive_anchor[6] * (1 + obj.coefs(m.real, n)[6])
        fee = .5 * m.kI * change**2 * bond**(-1)
        ctx['nxt'][11] -= fee / m.widths[12]
        ctx['static'][2] -= fee
        ctx['static'][17] += m.kI * change  # reduced equation index, full index 19
        return ctx

    def controls(m, n, ctx, eps, portfolio):
        plus = original_controls(m, n, ctx, eps, portfolio)
        if not portfolio:
            # quantities() calls this exactly once per equiprobable effective
            # branch. It accumulates every Euler term in this same static list.
            gamma = m.p.gamma[1]
            weight = m.p.beta / 8 * (1 + ctx['current_c'][1])**gamma * (1 + plus[8])**(-gamma)
            future = m.positive_anchor[17] * (1 + plus[17]) - m.qref
            ctx['static'][17] -= weight * m.kI * (future - ctx['goods'])
        return plus

    obj.state_terms, obj.next_controls = terms, controls
    return obj


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--factor', type=float, default=MAIN, choices=FACTORS)
    cli.add_argument('--order', type=int, choices=range(2, 8), required=True)
    cli.add_argument('--resume', action='store_true')
    args = cli.parse_args()
    engine(args.factor).solve(args.out, args.order, args.resume)
