"""Two delivery dates and a competitive tolling lane. Exploratory extension of 44, isolated from E01-E40."""
from itertools import product
from pathlib import Path

import numpy as np

from . import operations as op
from .record import HERE, read, require

SPEC = HERE/'batch_scope.json'
PLAN = read(SPEC)
FILES = [*op.FILES, SPEC, Path(__file__).resolve()]


def designs():
    for notice, second, processing, routing in product(*(PLAN[k] for k in
            ('notice', 'second', 'processing', 'routing'))):
        if not processing and routing:
            continue
        yield dict(notice=notice, second=second, processing=processing, routing=routing)


class Batch(op.Operations):
    """Orders C arrive in two batches. Current due is x[19], not the last order x[5].

    I can produce for own account and process material on behalf of D. T is chosen
    competitively by I at the given fee. D has an exogenous fraction of due inputs
    sourced as processing service. The fee clears that market. No separate subsidy.
    """
    def __init__(self, second, processing, routing, notice):
        require(0 <= second < 1 and 0 <= processing <= 1 and routing >= 0, 'Batch domain')
        super().__init__(notice=notice, **PLAN['fixed'])
        require(self.carry and self.origin == 17 and self.npositive == 18, 'Interior branch')
        self.late, self.tau = second, processing
        self.xi = routing*self.pref/self.qref
        self.theta = processing*self.c0.commitment/self.c0.q
        self.ns += 1
        self.nbasis += 1
        self.npositive += 1
        self.nu += 1
        self.center = np.insert(self.center, 19, self.c0.commitment)
        self.scale = np.insert(self.scale, 19, self.risk_scale*self.c0.commitment)
        # The shadow U can have either sign. Parametrize P* + U, never log U.
        self.positive_anchor = np.r_[self.positive_anchor, self.pref]

    def recover(self, x, y, h):
        current = x.copy()
        current[:, 5] = x[:, 19]
        z = super().recover(current, y[:, :18], h)
        p = self.p
        L, Cprev = x[:, 19], x[:, 5]
        due = (1-self.late)*z['c'] + self.late*Cprev
        toll = self.tau*L
        mix = toll-self.theta*z['q']
        charge = self.xi*mix
        fee = z['spot']-.5*z['m']+charge
        cost = .5*charge*mix
        adjustment = .5*p.adjustment_c*(z['c']-Cprev)**2
        correction = adjustment-z['ac']
        bond = z['bond_price']
        z['next_bonds'][:, 1] += (charge*toll-cost)/bond
        z['next_bonds'][:, 2] -= (charge*toll+correction)/bond
        z['next_bonds'][:, 3] = -z['next_bonds'][:, :3].sum(axis=1)
        z['raw_bond_sum'] -= (cost+correction)/bond
        z.update(ac=adjustment, due=L, due_next=due, toll=toll, own=z['q']-toll,
                 open_book=z['c']+self.late*Cprev,
                 sales=z['delivered']-toll, fee=fee, charge=charge,
                 mix_cost=cost, shadow_due=y[:, 18]-self.pref)
        return z

    def successors(self, x, z):
        result = super().successors(x, z)
        result[:, :, 19] = z['due_next'][:, None]
        return result

    def conditions(self, x, a, f, scaled=True, probabilities=None):
        # Existing E23 divides by C. It is replaced in full with a two-date Euler.
        raw = super().conditions(x, a, f, scaled, probabilities).reshape(len(x), 20)
        p = self.p
        prob = self.prob if probabilities is None else probabilities
        w = prob*p.beta*(f['consumption'][:, :, 2]/a['consumption'][:, None, 2])**-p.gamma[2]
        surplus = p.alpha_c*f['pb']*f['yb']/f['due']-f['spot']-self.tau*f['charge']
        g = a['shadow_due']-np.sum(w*surplus, axis=1)
        order = p.adjustment_c*(a['c']-x[:, 5])-(1-self.late)*a['shadow_due']
        order -= np.sum(w*(self.late*f['shadow_due']+p.adjustment_c*(f['c']-a['c'][:, None])), axis=1)
        unit = self.c0.spot if scaled else 1.
        raw[:, 3] += self.theta*a['charge']/unit
        raw[:, 5] = order/unit
        return np.column_stack((raw, g/(self.pref if scaled else 1.))).ravel()


def solve(case):
    m = Batch(**case)
    h = op.re.select_portfolio(m)
    s = h['solution']
    eig = s['closed_eigenvalues']
    diag = dict(anchor=m.stationary_check(s), linear=float(s['linear_equation_max_residual']),
                hedge=float(h['portfolio_scaled_residual']), neutral=int(np.sum(abs(eig-1)<2e-7)),
                radius=float(np.max(abs(eig))), margin=float(h['zero_risk_anchor_collateral_slack']),
                status=bool(h['portfolio_solver_success']), condition=float(s['graph_condition_number']))
    require(diag['linear']<PLAN['linear'] and diag['hedge']<PLAN['portfolio'] and
            diag['margin']>0 and diag['neutral']==3 and diag['radius']<1.00002, 'Batch local gate')
    return m, h, diag
