"""Producer support at a zero-risk price vector and cross-rule return paths."""

from dataclasses import dataclass, replace

import numpy as np

from model.dsge.economy import budgets
from model.dsge.state import effective_capacity, next_state, state_vector

from . import site_cost
from .record import HERE, read, require

SPEC = HERE / "site_verify_scope.json"
PLAN = read(SPEC)
RULES = PLAN["rules"]
CHECK = PLAN["thresholds"]


def profile(lag, rule):
    require(lag >= 1 and rule in RULES, "Construction technology")
    if lag == 1:
        return 1., 0.
    if rule == "even_work":
        return 1. / lag, 1. / lag
    return .5, .5 / (lag - 1)


def service(p, rule, j, x):
    m = p.construction_lag - 1
    a, b = profile(m+1, rule)
    return p.congestion * m * (a*j + b*x)**2


def service_gradient(p, rule, j):
    m = p.construction_lag - 1
    a, b = profile(m+1, rule)
    # At X=m*J the service level is J.
    return 2*p.congestion*m*j*a, 2*p.congestion*m*j*b


def producer_budget(p, rule, s, c):
    """Call actual E33 and replace only the congestion item for this comparison."""
    x = sum(s.construction)
    return (budgets(s, c, p)[1] - p.congestion * x * c.investment
            + service(p, rule, c.investment, x))


def next_month(p, state, choice):
    return next_state(state, choice, np.zeros_like(state.z), p)


def copy_choice(reference, **kw):
    return replace(reference, consumption=reference.consumption.copy(),
                   next_bonds=reference.next_bonds.copy(), **kw)


def slacks(p, state, c):
    k = effective_capacity(state, p)
    require(min(state.mature, c.inventory, state.inventory_prev,
                *state.ramp, *state.construction) >= 0., "Negative holding")
    return np.array([c.consumption[1], c.next_bonds[1]-p.debt_floors[1], c.investment,
                     c.q, k-c.q, k + p.inventory_survival*state.inventory_prev - state.commitment_prev])


@dataclass
class Support:
    p: object
    state: object
    c: object
    rule: str
    rent: float
    initial_value: float
    constant: float
    utilization: float
    shadow_min: float
    anchor_error: float

    def wealth(self, state):
        # P = F every month. There is no producer margin cash flow and the
        # financial owner's collateral never enters this budget.
        return (state.bonds[1] + self.p.inventory_survival * self.c.spot * state.inventory_prev
                + self.c.wm * state.mature + self.c.wz @ state.ramp
                + self.c.wb @ state.construction)

    def remainder(self, state, c):
        p, start = self.p, self.c.investment
        k = effective_capacity(state, p)
        z, u = c.q/k, self.utilization
        dj = c.investment - start
        dx = sum(state.construction) - sum(self.state.construction)
        # Exact polynomial perspective remainder for the given nu_Q = 2.
        require(p.nu_q == 2., "Non-cubic load cost needs its own remainder")
        loss = k*p.alpha_q/3 * (z-u)**2 * (z+2*u)
        loss += p.chi_j/2*dj**2 + service(p, self.rule, dj, dx)
        loss += p.adjustment_q/2 * (c.q-state.q_prev)**2
        loss += ((1-p.beta*p.inventory_survival)*c.spot+p.storage_linear)*c.inventory
        return loss + p.storage_quadratic/2*c.inventory**2


def recalculate(configured, rule):
    """Use only reference prices. Independently reconstruct the producer by annuities."""
    p, s0, c0, ref = site_cost.stationary(configured, rule)
    beta, survive, lag = p.beta, 1-p.depreciation, p.construction_lag
    require(not any(p.shock_scales) and not any(s0.z) and c0.spot == c0.forward == s0.old_forward
            and c0.gross_rate == 1/beta and c0.inventory == s0.inventory_prev == 0
            and not any(c0.positions) and not any(s0.old_positions)
            and p.gamma[1] == p.nu_q == 2.,
            "Fixed-price zero-risk branch only")
    u = ((c0.spot - c0.wage/p.al - p.m_bar) / p.alpha_q)**(1/p.nu_q)
    require(0 < u < 1, "Interior capacity use")
    v = p.alpha_q*p.nu_q/(1+p.nu_q)*u**(1+p.nu_q)
    d = beta*survive
    g = p.ramp_weights
    wm = v/(1-d)
    wz = np.array([v*sum(w*d**h for h, w in enumerate(g[i:])) + d**(len(g)-i)*wm
                   for i in range(len(g))])
    initial = float(wz[0] if len(wz) else wm)
    direct, following = service_gradient(p, rule, 1.)
    slope = p.chi_j + direct + following * sum(beta**i for i in range(1, lag))
    j = (beta**lag*initial - p.pj_bar) / slope
    # One derivative with respect to each inherited job. A producer
    # need not pay all construction costs when starting the project.
    wb = np.array([beta**h*initial-following*j*sum(beta**i for i in range(h))
                   for h in range(1, lag)])
    cap = j * survive**len(g) / p.depreciation
    ramp = j * survive**np.arange(len(g))
    k = cap + np.dot(g, ramp)
    s = replace(s0, mature=cap, ramp=ramp, construction=np.full(lag-1, j), q_prev=k*u)
    c = copy_choice(c0, q=s.q_prev, investment=j, wm=wm, wz=wz, wb=wb)
    premium = j*j * (p.chi_j/2 + p.congestion*(lag-1))
    c.consumption[1] = (1-beta)*s.bonds[1] + v*k - p.pj_bar*j - premium
    require(min(slacks(p, s, c)) > 0 and p.depreciation > 0, "Producer feasibility")
    weights = np.r_[wm, wz, wb, p.inventory_survival * c.spot]
    require(np.min(weights) > 0 and np.isfinite(p.debt_floors[1]), "Terminal lower bound")
    err = max(abs(c0.consumption[1] - c.consumption[1]), abs(c0.q - c.q),
              abs(c0.investment-j), abs(wm-c0.wm), ref["residual"],
              np.max(abs(np.r_[c0.wz-wz, c0.wb-wb]), initial=0.),
              max(abs(state_vector(s) - state_vector(s0))),
              max(abs(state_vector(s) - state_vector(next_month(p, s, c)))),
              abs(producer_budget(p, rule, s, c)))
    out = Support(p, s, c, rule, v, initial, premium, u, min(weights), err)
    out.anchor_error = max(err, abs(c.consumption[1] - (1-beta)*out.wealth(s) - premium))
    require(out.anchor_error < CHECK["anchor"], "Independent annuity audit")
    return out


def permanent(cert):
    """A permanently smaller producer, not a finite return perturbation."""
    p, s, c = cert.p, cert.state, cert.c
    cut = PLAN["permanent_start_cut"]
    tmax = PLAN["horizon"]
    k0 = effective_capacity(s, p)
    baseline = c.consumption[1]
    # By positivity of queue transitions every capacity stays between
    # (1-cut)K* and K*. The service outlay cannot exceed its reference.
    c_floor = baseline - cut*cert.rent*k0 - .5*p.adjustment_q*(cut*c.q)**2
    dom_floor = (1-cut)*k0 - s.commitment_prev
    require(0 < cut < 1 and min(c_floor, dom_floor) > 0, "Future feasibility")
    state, wealth0 = s, cert.wealth(s)
    utility = losses = worst = err = 0.
    minimum = np.inf
    for t in range(tmax):
        month = copy_choice(c, investment=(1-cut)*c.investment,
                            q=cert.utilization * effective_capacity(state, p))
        month.consumption[1] -= producer_budget(p, cert.rule, state, month)
        require(min(slacks(p, state, month)) > 0, "Permanent deviation feasibility")
        nxt = next_month(p, state, month)
        income = month.consumption[1]
        gap = cert.remainder(state, month)
        delta = income - baseline
        utility += p.beta**t * baseline * delta/income
        losses += p.beta**t * (gap + delta**2/income)
        if t == 0:
            first = delta
        err = max(err, abs(producer_budget(p, cert.rule, state, month)))
        worst = max(worst, abs(income + p.beta*cert.wealth(nxt) -
                               cert.wealth(state) - cert.constant + gap))
        minimum = min(minimum, income)
        state = nxt
    terminal = p.beta**tmax * (cert.wealth(state)-wealth0)
    require(first > 0 and losses > 0 and minimum >= c_floor-CHECK["one_period"]
            and err < CHECK["budget"] and worst < CHECK["one_period"]
            and abs(utility + losses + terminal) < CHECK["path"], "Supporting identity")
    return dict(first_consumption_change=first, utility_prefix=utility, future_upper=terminal,
                all_continuations_upper=-losses, permanent_start_penalty=-p.chi_j/2 *
                (cut*c.investment)**2 / (1-p.beta), c_floor=c_floor, capacity_floor=dom_floor,
                prefix_c_min=minimum, one_step_error=worst, budget_error=err,
                identity_error=abs(utility + losses + terminal))


def pulses(cert, other):
    """Choose the optimal finite-return perturbation on one two-pulse line."""
    p, c = cert.p, cert.c
    beta, survival = p.beta, 1 - p.depreciation
    lag, gap, r = p.construction_lag, PLAN["horizon"], p.ramp_length
    n = gap + lag + r + 1
    t = np.arange(n)
    direction = np.zeros(n)
    direction[0], direction[gap] = 1., -survival**gap
    backlog = np.convolve(direction, np.r_[0., np.ones(lag-1)])[:n]
    flow = survival**np.arange(n-lag)
    flow[:r] *= p.ramp_weights
    cap = np.convolve(direction, np.r_[np.zeros(lag), flow])[:n]
    dq = cert.utilization * np.diff(cap, prepend=0.)
    discount = beta**t
    J = c.investment
    future = sum(beta**k for k in range(1, lag))
    m = lag-1
    signed_advantage = p.congestion*J*(m-1)/(m+1)*(m-future)
    if cert.rule == "even_work":
        signed_advantage *= -1

    def curvature(rule):
        return float(discount @ (p.chi_j*direction**2 + 2*service(p, rule, direction, backlog)
                                 + p.adjustment_q*dq**2))

    own_h, other_h = curvature(cert.rule), curvature(other)
    dj, dx = service_gradient(p, other, J)
    raw = beta**lag*cert.initial_value - (p.pj_bar + p.chi_j*J + dj + future*dx)
    require(abs(signed_advantage - raw) < CHECK["one_period"] and other_h > 0 and own_h > 0,
            "Crossed price vector or curvature")
    slope = signed_advantage*(1 - (beta*survival)**gap)
    size = slope/other_h
    return size*direction, dict(mc_gap=signed_advantage, pulse=size, pulse_over_J=size/J,
                                own_loss=-.5*own_h*size**2, benefit=.5*other_h*size**2)


def return_path(cert, rule, starts, expected):
    """Rebuild all states and the current budget, paying only at the final date."""
    p, c = cert.p, cert.c
    state = cert.state
    smallest = np.full(6, np.inf)
    worst = 0.
    for t, step in enumerate(starts):
        month = copy_choice(c, investment=c.investment+step,
                            q=cert.utilization*effective_capacity(state, p))
        gap = producer_budget(p, rule, state, month)
        if t < len(starts)-1:
            month.next_bonds[1] -= gap*month.gross_rate
        else:
            month.consumption[1] -= gap
        smallest = np.minimum(smallest, slacks(p, state, month))
        worst = max(worst, abs(producer_budget(p, rule, state, month)))
        state = next_month(p, state, month)
    error = max(abs(state_vector(state)-state_vector(cert.state)))
    present = p.beta**(len(starts)-1) * (month.consumption[1]-c.consumption[1])
    require(min(smallest) > 0 and error < CHECK["terminal"] and worst < CHECK["budget"]
            and abs(present-expected) < CHECK["path"], "Physical or budget feasibility")
    return dict(pv=present, scaled_utility=present*c.consumption[1]/month.consumption[1],
                budget_error=worst, terminal_error=error, gain_error=abs(present-expected),
                **dict(zip(("min_c", "min_debt_slack", "min_J", "min_Q", "min_spare", "min_domain"),
                           smallest)))
