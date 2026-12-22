"""Full-coordinate checks of free and contracted toll production.

Recover output costs from the six physical plant cells and compute cash flows
separately for producer and client. No policy derivatives, fee formula from the
solver, or fixed-share ledgers are used to validate a flexible allocation.
"""
import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from model.dsge.economy import downstream_output
from model.dsge.residuals import evaluate
from model.dsge.state import Branch
from . import operations_audit as native, three_month_audit as ta, toll_choice as tc
from .record import check_hashes, close, digest, read, require


FILES = list(dict.fromkeys([*tc.FILES, *ta.FILES, Path(native.__file__).resolve(), Path(__file__).resolve()]))
PLAN = dict(ta.PLAN, designs=tc.CASES)
ROUTES = ('sc', 'mica', 'salt')


def detail(m, x, z):
    """Levels for the ledger, positive-slack screen and independent order prices."""
    p = m.p
    Q, A, P, T = z['q'], z['active'], z['spot'], z['toll']
    K = x[:, 6] + x[:, 9:11] @ p.ramp_weights
    L = x[:, 19]
    due = (1-m.late)*z['c'] + m.late*x[:, 5]
    fresh = (1-m.e)*L
    early = m.e*due/p.inventory_survival
    X = fresh + early
    require(min(A.min(), K.min(), L.min(), X.min()) > 0, 'Nonpositive capacity or order')
    share = T / X
    normal, client = fresh*share, early*share
    earmarked = early - client
    saved = p.inventory_survival*x[:, 18]
    shipped = Q + saved - z['inv']
    urgency = m.share*(shipped - early) - saved
    rush = np.maximum(0., urgency)
    U = m.u*rush
    mix = T - m.theta*Q
    bump = m.xi*mix
    dm = p.m_bar*np.expm1(x[:, 1])
    material = p.m_bar + dm
    r0 = m.c0.q/m.A
    mu = p.alpha_q*r0**m.b
    curve = m.b*mu/r0
    tt = np.column_stack([z['toll_'+k] for k in ROUTES])
    oo = np.column_stack([z['q_'+k] for k in ROUTES]) - tt
    feed = np.column_stack([z['feed_'+k] for k in ROUTES])
    # The new common steady point has T_bar/Q_bar = theta. Infer capacities
    # from that condition, never from the realized customer share of the batch.
    ct = A[:, None]*m.theta*m.mix
    co = A[:, None]*m.shares - ct
    require(min(ct.min(), co.min()) > 0, 'Dedicated plant capacity')
    def group(units, cap, slope, loading):
        speed = units/cap
        change = speed-r0
        marginal = mu + slope*change
        variable = mu*r0/(1+m.b) + mu*change + .5*slope*change**2
        ore = dm[:, None]*loading
        bill = (cap*variable + units*ore).sum(1)
        derivative = (cap*(variable - speed*marginal)).sum(1)/A
        return marginal + ore, bill, derivative
    mo, own_cost, own_a = group(oo, co, m.slopes, m.expo)
    mt, toll_cost, toll_a = group(tt, ct, curve, 1.)
    fee_gap = mt[:, 0] - mo[:, 0]
    g = bump + fee_gap
    # Solve the independent six-cell FOC by intersecting the two marginal
    # supply schedules at fixed total Q. The free interior root is not clipped.
    hn, ht = (co/m.slopes).sum(1), ct.sum(1)/curve
    own0 = mu + (Q - r0*co.sum(1) + dm*((co*m.expo)/m.slopes).sum(1))/hn
    toll0 = mu - curve*r0 + dm
    slope = m.xi + 1/hn + 1/ht
    root = (own0 - toll0 + m.xi*m.theta*Q)/slope
    if m.flexible:
        target, order_price, alloc = root, P, g
    else:
        target, order_price, alloc = m.tau*X, P + m.tau*g, T - m.tau*X
    fee = P - .5*material + g
    advance = order_price - m.share*U + p.storage_linear
    gain = p.alpha_c*z['pb']*z['yb']/L - (1-m.e)*order_price
    prepaid = m.e/p.inventory_survival*advance

    # Direct levels for cost, q marginal, active-line derivative, and K rent.
    operating = m.cscale*K*(A/K)**m.eta/m.eta
    change = m.chi*(A-x[:, 20])/K
    adjust = .5*change*(A-x[:, 20])
    activation = own_a + toll_a + m.eta*operating/A + change
    rent = ((m.eta-1)*operating + adjust)/K
    base = p.alpha_q*(Q/K)**p.nu_q
    legacy = p.alpha_q*(Q/A)**m.b
    dispatch = own_cost + toll_cost - Q*(dm + legacy/(1+m.b))
    line = own_cost + toll_cost - dm*Q + operating + adjust
    cq = line + material*Q + .5*p.adjustment_q*(Q-x[:, 4])**2
    j = z['j']
    dj = m.change*(j-x[:, 8])
    cj = j*(p.pj_bar*np.exp(x[:, 2]) + .5*p.chi_j*j + p.congestion*x[:, 7:9].sum(1))
    cj += .5*dj*(j-x[:, 8])
    ac = .5*p.adjustment_c*(z['c']-x[:, 5])**2
    extra = .5*(m.u*rush**2 + m.k*(Q-x[:, 17])**2 + m.xi*mix**2)
    storage = p.storage_linear*z['inv'] + .5*p.storage_quadratic*z['inv']**2
    adjust_i = m.factor*m.c0.spot/m.c0.q*(z['inv']-x[:, 18])
    stock = .5*adjust_i*(z['inv']-x[:, 18])
    custody = p.storage_linear*early

    # Current ordinary purchases and next-period prepayments bear the same
    # production-date fraction. Last period's prepayment is not charged again.
    self_sales = P*(z['ds']+fresh-normal) + (P-m.share*U)*earmarked
    processing = fee*normal + (fee-m.share*U)*client
    bill = self_sales + processing
    supplied = .5*material*T
    bonds = np.column_stack((x[:, 11:14], -x[:, 11:14].sum(1)))
    old_h = np.column_stack((x[:, 14:16], -x[:, 14:16].sum(1)))
    settlement = old_h*(P-x[:, 16])[:, None]
    cash = z['consumption'] + z['next_bonds']*z['bond_price'][:, None] - bonds
    cash[:, 0] -= z['w']*z['nw']
    cash[:, 1] += z['w']*Q/p.al + cq + cj + storage + stock + extra - supplied - bill - settlement[:, 0]
    cash[:, 2] += z['w']*z['nd'] + bill + supplied + custody + ac - z['pb']*z['yb'] - settlement[:, 1]
    cash[:, 3] -= settlement[:, 2]
    resource = z['output'] - z['consumption'].sum(1) - cq - cj - ac - storage - stock - extra - custody

    expected = dict(due=L, due_next=due, batch_new=X, committed_own=X-T, own=Q-T,
                    unassigned=Q-X, fraction=share, earmarked=earmarked, client=client,
                    physical=z['inv']+early, delivered=shipped, physical_delivery=z['ds']+L,
                    m=material, capacity=K, chosen=A, U=U, hurry=rush, deviation=Q-x[:, 17],
                    fee=fee, charge=g, seg_fee=fee_gap, point_price=order_price, advance_price=advance,
                    extra=extra, storage=storage, ac=ac, cq=cq, cj=cj, dispatch_cost=dispatch,
                    dispatch_mc=mo[:, 0]-legacy-dm, delta_MC=mo[:, 0]-base-dm,
                    delta_rent=rent-p.nu_q/(1+p.nu_q)*base*Q/K, line_expense=line,
                    activation=activation, changing=change, dJ=dj, adjustment=stock, adjust_deriv=adjust_i)
    errors = {'ledger_'+k: z[k] - v for k, v in expected.items()}
    errors.update(processing_market=T-target, processing_foc=z['fee']+.5*material-P-g,
                  toll_choice=alloc, toll_schedule=g-slope*(T-root),
                  ordinary_stock=z['own']+saved-z['inv']-z['earmarked']-z['ds']-fresh+normal,
                  processing_stock=T-z['client']-normal,
                  physical_supply=Q+saved+m.e*L-z['ds']-L-z['physical'],
                  earmarked_release=p.inventory_survival*z['earmarked']-(1-share)*m.e*due,
                  client_release=p.inventory_survival*z['client']-share*m.e*due,
                  invoice=bill+supplied+custody-P*z['ds']-order_price*fresh-advance*early,
                  route_toll=abs(tt-T[:, None]*m.mix).max(1), route_own=oo.sum(1)+T-Q,
                  toll_mc=np.ptp(mt, axis=1), own_mc=np.ptp(mo, axis=1),
                  feeds=abs(feed-m.usable*(ct+co)).max(1),
                  bond_ledger=z['bond_price']*z['raw_bond_sum']+cash.sum(1))
    err = np.max(abs(np.array(list(errors.values()))), axis=0)
    for idx, owner in enumerate('WIDF'):
        errors['E33.budget_'+owner] = cash[:, idx]
    errors['E38.final_resources_redundant_audit'] = resource
    floor = np.minimum.reduce([A-Q, K-A, urgency, (1-m.share)*(shipped-early)-normal,
            fresh, early, client, earmarked, normal, fresh-normal, T, X-T, target, X-target, slope,
            Q-X, fee-m.share*U, P-m.share*U, z['inv'], z['planned'], z['ds'], z['j'], z['c'],
            oo.min(1), tt.min(1), (co*m.usable-oo).min(1), (ct*m.usable-tt).min(1),
            (p.m_bar+dm[:, None]*m.expo).min(1), z['consumption'].min(1),
            (z['next_bonds'][:, :3]-p.debt_floors).min(1),
            z['next_bonds'][:, 3]*z['bond_price']-z['collateral']*P*abs(z['h'][:, 2])])
    require(np.isfinite(err).all() and np.isfinite(floor).all() and np.isfinite(cash).all()
            and np.isfinite(resource).all(), 'Nonfinite allocation')
    return dict(errors=errors, error=err, floor=floor, charge=g, target=target, fraction=share,
                activation=activation, changing=change, rent=rent, net_mc=p.m_bar+mo[:, 0]-m.theta*bump,
                due=due, U=U, adjust_i=adjust_i, dJ=dj, gain=gain, prepaid=prepaid)

def audit(m, x, policy, today=None):
    """Check one full 16-way kernel in 23-state coordinates at each reached state."""
    x = np.atleast_2d(x)
    p = m.p
    n = len(m.prob)
    require(m.ns == 23 and m.nu == 22 and n == 16 and m.l == 2 and m.interior and not m.delayed
            and np.all(m.prob == 1/16) and np.all(abs(m.eps) == 1)
            and len(np.unique(m.eps, axis=0)) == 16, 'Kernel or state')
    close(m.theta, m.ded, 1.e-11)
    close(m.tau*m.c0.commitment*(1-m.e+m.e/m.loss), m.theta*m.c0.q, 1.e-11)
    z = policy(x) if today is None else today
    nxt = m.successors(x, z)
    require(nxt.shape == (len(x), n, m.ns) and np.isfinite(nxt).all(), 'Successors')
    flat = nxt.reshape(-1, m.ns)
    f = policy(flat)
    cur, child = detail(m, x, z), detail(m, flat, f)
    controls = {k: v.reshape(len(x), n, *v.shape[1:]) for k, v in f.items()}
    reduced = m.conditions(x, z, controls, False).reshape(len(x), m.nu)
    news = 4*(x[:, 0]-x[:, 21])
    known = p.shock_persistence[0]*x[:, 0] + .5*news + x[:, 22]
    incoming = known[:, None] + .0025*m.eps[:, 0]
    for i, xi in enumerate(x):
        s, c = native.unpack(m, xi, z, i)
        sl = slice(i*n, (i+1)*n)
        branches = [Branch(m.prob[j], m.eps[j], *native.unpack(m, nxt[i, j], f, i*n+j))
                    for j in range(n)]
        check = evaluate(s, c, branches, p)
        require(not check['domain_errors'], str(check['domain_errors']))
        r = check['residuals'].copy()
        r.update({k: v[i] for k, v in cur['errors'].items()})
        r['six_cells'] = cur['error'][i]
        r['six_cells_next'] = max(child['error'][sl])
        r['raw_reduced'] = max(abs(reduced[i]))
        r['toll_choice_next'] = max(abs(child['errors']['toll_choice'][sl]))
        for owner in 'WIDF':
            r['next_budget_'+owner] = max(abs(child['errors']['E33.budget_'+owner][sl]))
        r['forecast_resource'] = max(abs(child['errors']['E38.final_resources_redundant_audit'][sl]))
        r['settlement'] = max(abs(z['settlement_error'][i]), max(abs(f['settlement_error'][sl])))

        # Native AR check plus the two promised arrivals of the original draw.
        r.update(arrival=max(abs(nxt[i, :, 0]-incoming[i])), known=max(abs(nxt[i, :, 21]-known[i])),
                 third=max(abs(nxt[i, :, 22]-.25*news[i])), innovation=abs(abs(news[i])-.01))
        for j in range(n):
            key = f'E10_E12_E29_E30.transition_branch_{j}[0]'
            r[key] -= .5*news[i] + xi[22]
            close(r[key], nxt[i, j, 0]-incoming[i, j], 1.e-13)
        L, C, due = xi[19], c.commitment, cur['due'][i]
        r['E03.downstream_technology'] = c.output_b-downstream_output(replace(s, commitment_prev=L), c, p)
        r['E25.LC_market'] = (c.q+p.inventory_survival*xi[18]-c.flexible-(1-m.e)*L-c.inventory
                              -m.e*due/p.inventory_survival)
        r['book_flow'] = L+m.late*xi[5]+C-L-due-m.late*C
        r['book_transition'] = max(abs(nxt[i, :, 19]+m.late*nxt[i, :, 5]-C-m.late*xi[5]))
        for name, pos, val in [('plan', 17, z['planned'][i]), ('stock', 18, c.inventory),
                               ('due', 19, due), ('A', 20, z['active'][i]), ('J', 8, c.investment)]:
            r[name+'_transition'] = max(abs(nxt[i, :, pos]-val))
        # Deliveries from old prepayments keep the production-date ownership.
        # The child's own fraction only sets the split of its newly made goods.
        for name, share in [('client', cur['fraction'][i]), ('earmarked', 1-cur['fraction'][i])]:
            r[name+'_transition'] = max(abs(p.inventory_survival*z[name][i]-share*m.e*nxt[i, :, 19]))
        w = m.prob[:, None]*p.beta*(f['consumption'][sl]/c.consumption)**(-np.asarray(p.gamma))
        wi, wd = w[:, 1], w[:, 2]
        r['plan_foc'] = wi @ (z['planned'][i]-f['q'][sl])
        r['activation'] = cur['activation'][i] - wi @ child['changing'][sl]
        r['E09.production_foc'] = (c.spot-c.wage/p.al-cur['net_mc'][i]-m.share*cur['U'][i]
                - m.k*(c.q-xi[17]) - p.adjustment_q*(c.q-xi[4])
                + p.adjustment_q*(wi @ (f['q'][sl]-c.q)))
        rent = cur['rent'][i]
        dep = 1-p.depreciation
        r['E14.mature_envelope'] = c.wm-rent-dep*(wi @ f['shadow'][sl, 0])
        for j, index in enumerate((4, 0)):
            r[f'E14.ramp_envelope_{j}'] = c.wz[j]-p.ramp_weights[j]*rent-dep*(wi @ f['shadow'][sl, index])
        r['E15.construction_envelope_1'] -= cur['dJ'][i]
        investment = (p.pj_bar*np.exp(xi[2]) + p.chi_j*c.investment + p.congestion*(xi[7]+xi[8])
                      + cur['dJ'][i] - wi @ f['shadow'][sl, 2])
        r['E16.investment.complementarity'] = c.investment*investment
        r['E16.investment.dual_violation'] = min(0., investment)
        r['investment_interior'] = investment
        gap = (c.spot - m.share*cur['U'][i] + p.storage_linear + p.storage_quadratic*c.inventory
               + cur['adjust_i'][i] - wi @ (p.inventory_survival*(f['spot'][sl]+(1-m.share)*child['U'][sl])
                                             + child['adjust_i'][sl]))
        r['stock_interior'] = gap
        r['E24.inventory.dual_violation'] = min(0., gap)
        r['E24.inventory.complementarity'] = gap*c.inventory
        shadow = z['shadow_due'][i]
        r['due_shadow'] = shadow + cur['prepaid'][i] - wd @ child['gain'][sl]
        r['E23.procurement_foc'] = (p.adjustment_c*(C-xi[5]) - (1-m.late)*shadow
                                    - wd @ (m.late*f['shadow_due'][sl]+p.adjustment_c*(f['c'][sl]-C)))
        floor = min(cur['floor'][i], min(child['floor'][sl]), check['diagnostics']['collateral_slack'],
                    check['diagnostics']['min_successor_F_net_worth'])
        require(np.isfinite([*r.values(), floor]).all(), 'Nonfinite audit')
        key = max(r, key=lambda k: abs(r[k]))
        forecast = float(m.prob @ f['spot'][sl])
        yield dict(raw={k: float(v) for k, v in r.items()}, peak=float(abs(r[key])), binding=key,
                   inventory=float(gap), settlement=float(r['settlement']), floor=float(floor),
                   resource=float(r['E38.final_resources_redundant_audit']), forecast=forecast,
                   premium=float(forecast-c.forward), basis=float(c.forward-c.spot))


def two_step(m, x, policy, reports=None):
    """Order derivative after eliminating both shadows, integrating all 16 x 16 grandchildren."""
    x = np.atleast_2d(x)
    z = policy(x)
    y = m.successors(x, z).reshape(-1, m.ns)
    f = policy(y)
    u = m.successors(y, f).reshape(-1, m.ns)
    g = policy(u)
    p, n, late = m.p, len(m.prob), m.late
    require(n == 16 and len(u) == len(x)*256, 'Two-step kernel')
    now, first, last = detail(m, x, z), detail(m, y, f), detail(m, u, g)
    if reports is not None:
        require(len(x) == 1, 'One recorded checkpoint at a time')
        reports.append(dict(minimum_slack=float(min(t['floor'].min() for t in (now, first, last))),
                            allocation_error=float(max(t['error'].max() for t in (now, first, last))),
                            settlement=float(max(abs(v['settlement_error']).max() for v in (z, f, g)))))
    w = m.prob*p.beta*(f['consumption'][:, 2].reshape(-1, n)/z['consumption'][:, 2, None])**(-p.gamma[2])
    w2 = (np.outer(m.prob, m.prob).ravel()*p.beta**2
          * (g['consumption'][:, 2].reshape(-1, n*n)/z['consumption'][:, 2, None])**(-p.gamma[2]))
    today = p.adjustment_c*(z['c']-x[:, 5]) + (1-late)*now['prepaid']
    future = (1-late)*first['gain'] - late*first['prepaid'] + p.adjustment_c*(f['c']-y[:, 5])
    return today - np.sum(w*future.reshape(-1, n), axis=1) - late*np.sum(w2*last['gain'].reshape(-1, n*n), axis=1)


def load_policy(key, path, degree):
    """The production driver passes 6. Tests can read a separate, labelled lower-order fixture."""
    require(key in tc.CASES and path.name == f'order{degree}.npz', 'Policy path')
    meta = read(path.with_suffix('.json'))
    check_hashes(meta, tc.FILES)
    require(meta['order'] == degree and meta['case'] == tc.CASES[key] and
            meta['policy_sha256'] == digest(path) and len(meta['history']) == degree-1, 'Policy metadata')
    engine = tc.engine(key)
    m = engine.load(path)
    require(len(m.real) == degree and len(m.hedges) == degree-1 and
            m.flexible == tc.CASES[key]['flexible'], 'Frozen choice')
    return m, tc.tm.qp.frozen_class(engine), meta['policy_sha256']


def driver():
    mod = ta.driver()
    mod.FILES, mod.PLAN, mod.rd = FILES, PLAN, SimpleNamespace(CASES=tc.CASES)
    base = mod.au.replay
    fields = [*mod.au.FIELDS, 'fraction']
    prior_gate = mod.passed
    def passed(record):
        return prior_gate(record) and all(q['minimum_slack'] > 0
            and q['allocation_error'] <= PLAN['limit'] and q['settlement'] <= PLAN['settlement']
            for q in record['direct'])
    mod.passed = passed

    def replay():
        r = base()
        r.FIELDS = fields
        run = r.follow
        r.au = SimpleNamespace(audit=audit, two_step=two_step)
        def follow(m, f, name, initial, tape, series, direct):
            reports = []
            start = len(direct)
            r.au.two_step = lambda m, x, policy: two_step(m, x, policy, reports)
            try:
                status = run(m, f, name, initial, tape, series, direct)
            finally:
                r.au.two_step = two_step
            for item, extra in zip(direct[start:], reports, strict=True):
                item.update(extra)
            return status
        r.follow = follow
        return r
    def frozen(key, root, unused):
        path = root/key/'order6.npz'
        m, wrapper, sha = load_policy(key, path, 6)
        mod.oi = SimpleNamespace(op=SimpleNamespace(au=SimpleNamespace(rat=SimpleNamespace(Frozen=wrapper))))
        return m, path, sha
    mod.au.replay, mod.au.FIELDS, mod.frozen = replay, fields, frozen
    return mod


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--key', choices=tc.CASES, required=True)
    for arg in ['root', 'out']:
        p.add_argument('--'+arg, type=Path, required=True)
    args = p.parse_args()
    driver().replay(args.key, args.root, None, args.out)
