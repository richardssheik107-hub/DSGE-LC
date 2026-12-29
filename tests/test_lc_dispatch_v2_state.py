"""Synthetic checkpoint fixtures only. No equilibrium or private history required."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_v2_state as state


class Toy:
    ix, mode, closure, extra, nu = 1, 'near', 'worker', False, 32
    prob = np.full(8, .125)

    def __init__(self):
        p = SimpleNamespace(shock_persistence=(.5,.6,.7,.8), shock_scales=(.1,.2,.3,.4),
                            depreciation=.1, storage_linear=.02, al=1.)
        self.m = SimpleNamespace(ns=27, p=p, e=.25, late=.25, tau=.5, loss=.99, share=.25,
                                 pickup_r=.09375, title_excluded=0., u=.5, flex_k=.5,
                                 eps=state.SIGNS.copy(), prob=np.full(16, 1./16),
                                 now=.5, later=.25, end=.25, primitive=(.2,.2,.3,.4),
                                 positive_anchor=np.ones(24), qref=1., kR=1.,
                                 c0=SimpleNamespace(flexible=2.), feed0=np.ones(2),
                                 mix=np.array([.5,.25,.25]), successors=self.successors)

    def allocation(self, x, v):
        n = len(x)
        y = np.exp(v[:, :24])
        q, j, c, _, spot, F, _ = y[:, :7].T
        due = x[:, 19]
        nxt = .75*c+.25*x[:, 5]
        reserve = nxt/3.96
        old = .09375*(4*due-3*x[:, 5])
        held = .09375*x[:, 5]
        picked = due-held+.99*old
        ds = q+.99*x[:, 18]-.75*due-reserve-(y[:, 17]-1.)
        advance = spot+.02
        invoice = spot*(ds+.75*due)+advance*reserve
        bill = held*.02
        income = np.column_stack((q, invoice-.02*reserve-q, -invoice-bill))
        income[:, 1:] += x[:, 14:16]*(spot-x[:, 16])[:, None]
        bonds = x[:, 11:14]+income-1.
        zero = np.zeros(n)
        return dict(q=q, j=j, c=c, spot=spot, forward=F, planned=y[:, 16], inv=y[:, 17]-1.,
                    a_sc=y[:, 19], a_mica=y[:, 20], a_salt=y[:, 21],
                    held=held, held_old=old, picked=picked, due=due, due_next=nxt, ds=ds,
                    gate_out=ds+picked, plant_stock=y[:, 17]-1.+reserve+held,
                    earmarked=reserve/2, client=reserve/2, point_price=spot,
                    advance_price=advance, U=zero, charge=zero, dispatch_bill=bill,
                    next_bonds=state._positions(bonds), h=state._positions(v[:, 24:26]),
                    nw=q, pb=spot, yb=zero, nd=zero, cq=zero, cj=zero, extra=zero,
                    adjustment=zero, storage=zero, ac=zero, toll=zero,
                    q_sc=spot*0+.9, q_mica=spot*0+.8,
                    raw_start=x[:, 25:], raw_buy=np.ones((n, 2)), raw_rho=np.zeros((n, 2)),
                    raw_use=np.tile([.9,.8], (n, 1)), raw_end=x[:, 25:]+[.1,.2])

    def successors(self, x, z):
        return state.timed.transition(self, x, z)

    def move(self, x, z):
        return self.successors(x, z)[:, 1::2]

    def fixture(self):
        X, V = [np.ones((1, 27))], []
        X[0][:, :4] = X[0][:, 23:] = 0.
        X[0][:, 18] = .5
        for j in range(5):
            v = np.zeros((8**j, 32))
            v[:, 0] = np.log(2.)
            v[:, 2] = .01*(np.arange(len(v)) % 8)
            v[:, 4:6] = [.02*j, -.01*j]
            v[:, 16:18] = [.03*j, np.log(1.5)]
            v[:, 24:26] = [.3,-.1]
            V.append(v)
            if j < 4:
                X.append(self.move(X[j], self.allocation(X[j], v)).reshape(-1, 27).copy())
        return X, V


class Checkpoints(unittest.TestCase):
    def test_all_layers_without_access_to_root_or_date_source(self):
        t = Toy()
        X, V = t.fixture()
        for a in X+V:
            a.setflags(write=False)
        errors = state.check(t, X, V)
        self.assertTrue(all(f'x{i:02d}' in errors for i in range(27)))
        self.assertLess(max(errors.values()), 1.e-12)

    def test_replaced_precommitments_even_when_factory_stock_unchanged(self):
        t = Toy()
        X, V = t.fixture()
        # Keep due fixed. Change the previous order, offsetting the older
        # paid lot in free goods. The checkpoint's gross stock stays fixed.
        X[2][0, 5] += .01
        X[2][0, 18] += .03*.09375
        X[2][1, 17] += .04
        errors = state.check(t, X, V)
        self.assertAlmostEqual(errors['x05'], .01)
        self.assertAlmostEqual(errors['cohort_carry'], .03)
        self.assertAlmostEqual(errors['plan'], .04)
        self.assertGreater(errors['predetermined'], .03)
        self.assertGreater(errors['restart'], .03)

    def test_replace_inherited_contract_and_demand_queue_at_terminal(self):
        t = Toy()
        X, V = t.fixture()
        X[4][-1, [16, 24, 26]] += [.05, .06, .07]
        errors = state.check(t, X, V)
        for k, d in ((16,.05), (24,.06), (26,.07)):
            self.assertAlmostEqual(errors[f'x{k}'], d)
        self.assertAlmostEqual(errors['uninterrupted'], .07)


if __name__ == '__main__':
    unittest.main()
