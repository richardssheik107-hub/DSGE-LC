"""Section 145. Frozen, original-level checks with two independent self-owned ore accounts.

The native model evaluator supplies the unchanged equations. Rebuild the six
production cells, both inventories, invoices, opportunity costs, all budgets,
changes in activity and conditional choice rules from physical levels. Neither
the local polynomial derivatives nor the one-off feed experiment are inputs.
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from model.dsge.economy import downstream_output
from model.dsge.residuals import evaluate
from model.dsge.state import Branch
from . import feed_jet as fj, operations_audit as native, plant_queue_audit as prior
from .record import check_hashes, close, digest, read, require

FILES = list(dict.fromkeys([*fj.FILES, *prior.FILES, Path(native.__file__).resolve(), Path(__file__).resolve()]))
PLAN = dict(prior.PLAN, order=5, designs=fj.CASES)
ROUTES = ('sc', 'mica', 'salt')
ORES = ROUTES[:2]
# Reserve in feed_access.observables is a deviation. Physical level also
# recorded, in months of that line's own steady throughput. Direct has none.
ALIASES = dict(arrivals='raw_buy', use='raw_use', pressure='raw_rho',
               opening='raw_start', reserve='raw_end', losses='raw_loss')
FIELDS = [*fj.fa.LABELS[-8:], *[name+'_'+k for name in ('opening', 'opening_level',
          'reserve_level', 'losses') for k in ORES], *['own_'+k for k in ROUTES],
          *['rate_'+k for k in ROUTES], 'raw_cost', 'raw_dispatch', 'raw_raise',
          'bond_W', 'bond_I', 'bond_D', 'position_I', 'position_D']


def attach(m, z):
    """Expose archive columns without changing a control or the next state."""
    out = {}
    for i, k in enumerate(ROUTES):
        out['own_'+k] = z['q_'+k]-z['toll_'+k]
        out['rate_'+k] = z['raw_rate'][:, i]
        if k in ORES:
            for name, key in ALIASES.items():
                out[name+'_'+k] = z[key][:, i]
            for tag in ('opening', 'reserve'):
                out[tag+'_level_'+k] = float(m.storage)+out[tag+'_'+k]
    out.update({'bond_'+k: z['next_bonds'][:, j] for j, k in enumerate('WID')})
    out.update({'position_'+k: z['h'][:, j] for j, k in enumerate('ID')})
    return dict(z, **out)


def detail(m, x, z):
    """Static ledgers and inputs for independently discounted equations."""
    p = m.p
    Q, T, P, J, C, I = (z[k] for k in ('q', 'toll', 'spot', 'j', 'c', 'inv'))
    K = x[:, 6] + x[:, 9:11]@p.ramp_weights
    a = np.column_stack([z['a_'+k] for k in ROUTES])
    tolled = np.column_stack([z['toll_'+k] for k in ROUTES])
    own = np.column_stack([z['q_'+k] for k in ROUTES])-tolled
    old_inv = p.inventory_survival*x[:, 18]
    L = x[:, 19]
    due = (1-m.late)*C+m.late*x[:, 5]
    early, fresh = m.e*due/p.inventory_survival, (1-m.e)*L
    batch = fresh+early
    client, pledged = m.tau*early, (1-m.tau)*early
    shipped = Q+old_inv-I
    urgency = m.share*(shipped-early)-old_inv
    rush = np.maximum(0., urgency)
    U = m.u*rush
    mismatch = T-m.theta*Q
    dm = p.m_bar*np.expm1(x[:, 1])
    material = p.m_bar+dm

    # The area dedicated to processing is set at the stationary toll share,
    # which need not be theta. The toll flow is allocated at fixed proportions.
    ded = m.tau*m.c0.commitment*(1-m.e+m.e/p.inventory_survival)/m.c0.q
    reserved = m.mix*ded
    self_share = m.shares-reserved
    own_cap, toll_cap = a*self_share, a*reserved
    require(min(own_cap.min(), toll_cap.min(), K.min(), L.min()) > 0., 'Production denominator')
    unit = self_share[:2]*m.c0.q
    use = own[:, :2]/unit
    arrivals = z['raw_buy']
    pressure = z['raw_rho']
    start = x[:, 25:] if m.storage else np.zeros_like(use)
    balance = start+arrivals-use
    end = balance if m.storage else np.zeros_like(balance)
    fee = .5*((m.kR*(arrivals-1.)**2 + m.kB*end**2)*unit).sum(1)
    r0 = m.c0.q/m.A
    mu = p.alpha_q*r0**m.b
    slope = mu*m.b/r0

    def cell(volume, cap, curve, exposure):
        rate = volume/cap
        d = rate-r0
        marginal = mu+curve*d+dm[:, None]*exposure
        value = cap*(mu*r0/(1+m.b)+mu*d+.5*curve*d**2)+volume*dm[:, None]*exposure
        return marginal, value, (value-volume*marginal)/cap

    pure, own_bill, own_entry = cell(own, own_cap, m.slopes, m.expo)
    toll_mc, toll_bill, toll_entry = cell(tolled, toll_cap, slope, 1.)
    # Only self-owned spodumene and mica face the feed shadow values. They
    # affect marginal costs, not the processing bill or expenditure on tonnes.
    adjusted = pure.copy()
    adjusted[:, :2] += pressure
    unit_mc = adjusted[:, 2]  # brine, no ore-arrival wedge
    derivative = toll_mc@m.mix-unit_mc
    g = derivative+m.xi*mismatch
    processing = P-.5*material+g
    point = P+m.tau*g
    advance = point-m.share*U+p.storage_linear
    gain = p.alpha_c*z['pb']*z['yb']/L-(1-m.e)*point
    prepaid = m.e/p.inventory_survival*advance

    # Independent no-wedge counterfactual at the same Q, T and operating hours.
    # Used only to reconcile the recorded incremental reallocation bill.
    h = own_cap/m.slopes
    pre_mc = mu+(Q-T-r0*own_cap.sum(1)+dm*(h@m.expo))/h.sum(1)
    pre = own_cap*(r0+(pre_mc[:, None]-mu-dm[:, None]*m.expo)/m.slopes)
    pre_bill = cell(pre, own_cap, m.slopes, m.expo)[1]
    dispatch = (own_bill-pre_bill).sum(1)
    op = m.cscale*K[:, None]*(a/K[:, None])**m.eta/m.eta
    changes = m.chi*(a-x[:, 20:23])/K[:, None]
    adjust = .5*changes*(a-x[:, 20:23])
    entry = (self_share*own_entry+reserved*toll_entry)/m.shares + m.eta*op/a + changes
    rent = (((m.eta-1)*op + adjust)@m.shares)/K
    line = (own_bill+toll_bill).sum(1)+(op+adjust)@m.shares+fee-dm*Q
    cq = material*Q+line+.5*p.adjustment_q*(Q-x[:, 4])**2
    ref = p.alpha_q*(Q/K)**p.nu_q
    first = p.alpha_q*(Q/a[:, 0])**m.b
    reference_bill = Q*first/(1+m.b)+op[:, 0]+adjust[:, 0]
    reference_rent = ((m.eta-1)*op[:, 0]+adjust[:, 0])/K
    dj = m.change*(J-x[:, 8])
    cj = J*(p.pj_bar*np.exp(x[:, 2])+.5*p.chi_j*J+p.congestion*x[:, 7:9].sum(1))+.5*dj*(J-x[:, 8])
    ac = .5*p.adjustment_c*(C-x[:, 5])**2
    extra = .5*(m.u*rush**2+m.k*(Q-x[:, 17])**2+m.xi*mismatch**2)
    storage = p.storage_linear*I+.5*p.storage_quadratic*I**2
    adjust_i = m.factor*m.c0.spot/m.c0.q*(I-x[:, 18])
    stock = .5*adjust_i*(I-x[:, 18])
    custody = p.storage_linear*early

    # No cash changes hands on the release of last period's prepaid goods.
    sales = P*(z['ds']+(1-m.tau)*fresh)+(P-m.share*U)*pledged
    services = processing*m.tau*fresh+(processing-m.share*U)*client
    supplied = .5*material*T
    transfer = sales+services+supplied
    bonds = np.column_stack((x[:, 11:14], -x[:, 11:14].sum(1)))
    old_h = np.column_stack((x[:, 14:16], -x[:, 14:16].sum(1)))
    settle = old_h*(P-x[:, 16])[:, None]
    cash = z['consumption'] + z['next_bonds']*z['bond_price'][:, None] - bonds
    cash[:, 0] -= z['w']*z['nw']
    cash[:, 1] += z['w']*Q/p.al+cq+cj+storage+stock+extra-transfer-settle[:, 0]
    cash[:, 2] += z['w']*z['nd']+transfer+custody+ac-z['pb']*z['yb']-settle[:, 1]
    cash[:, 3] -= settle[:, 2]
    resource = z['output']-z['consumption'].sum(1)-cq-cj-ac-storage-stock-extra-custody
    expected = dict(due=L, due_next=due, batch_new=batch, committed_own=batch-T, own=Q-T,
                    unassigned=Q-batch, earmarked=pledged, client=client, physical=I+early,
                    delivered=shipped, physical_delivery=z['ds']+L, m=material, capacity=K,
                    active=a@m.shares, chosen=a[:, 0], activation=entry[:, 0], changing=changes[:, 0],
                    U=U, hurry=rush, deviation=Q-x[:, 17], fee=processing, seg_fee=derivative,
                    charge=g, point_price=point, advance_price=advance, raw_cost=fee,
                    raw_dispatch=dispatch, raw_raise=unit_mc-pre_mc, extra=extra, storage=storage,
                    ac=ac, cq=cq, cj=cj, line_expense=line, dJ=dj, adjustment=stock, adjust_deriv=adjust_i,
                    delta_MC=unit_mc-dm-ref, delta_rent=rent-p.nu_q/(1+p.nu_q)*ref*Q/K,
                    dispatch_mc=unit_mc-dm-first, dispatch_cost=line-reference_bill,
                    dispatch_rent=rent-reference_rent)
    errors = {'ledger_'+k: z[k]-v for k, v in expected.items()}
    errors.update(toll_rule=T-m.tau*batch, own_total=own.sum(1)+T-Q,
                  own_stock=own.sum(1)+old_inv-I-pledged-z['ds']-(1-m.tau)*fresh,
                  toll_stock=T-client-m.tau*fresh, total_stock=Q+old_inv+m.e*L-z['ds']-L-z['physical'],
                  invoice=transfer+custody-P*z['ds']-point*fresh-advance*early,
                  bond_ledger=z['bond_price']*z['raw_bond_sum']+cash.sum(1))
    for j, k in enumerate(ROUTES):
        errors['toll_split_'+k] = tolled[:, j]-T*m.mix[j]
        errors['capacity_'+k] = z['feed_'+k]-m.usable*m.shares[j]*a[:, j]
        errors['own_rate_'+k] = z['raw_rate'][:, j]-own[:, j]/own_cap[:, j]
        errors['marginal_'+k] = adjusted[:, j]-unit_mc
        errors['entry_'+k] = z['entry_'+k]-entry[:, j]
        errors['change_'+k] = z['change_'+k]-changes[:, j]
    for j, k in enumerate(ORES):
        errors['no_extra_shock_'+k] = z['raw_loss'][:, j]
        errors['use_'+k] = z['raw_use'][:, j]-use[:, j]
        errors['opening_'+k] = z['raw_start'][:, j]-start[:, j]
        errors['reserve_'+k] = z['raw_end'][:, j]-end[:, j]
        errors['material_balance_'+k] = z['raw_end'][:, j]-balance[:, j]
        errors['arrival_foc_'+k] = pressure[:, j]-m.kR*(arrivals[:, j]-1.)
    allocation = np.maximum.reduce([abs(v) for v in errors.values()])
    for j, owner in enumerate('WIDF'):
        errors['E33.budget_'+owner] = cash[:, j]
    errors['E38.final_resources_redundant_audit'] = resource
    floor = np.minimum.reduce([
        urgency, (1-m.share)*(shipped-early)-m.tau*fresh, fresh, early, client, pledged, T, batch-T,
        Q-batch, processing-m.share*U, P-m.share*U, I, z['planned'], z['ds'], J, C,
        own.min(1), tolled.min(1), (m.usable*own_cap-own).min(1), (m.usable*toll_cap-tolled).min(1),
        (K[:, None]-a).min(1), (p.m_bar+dm[:, None]*m.expo).min(1),
        z['consumption'].min(1), (z['next_bonds'][:, :3]-p.debt_floors).min(1),
        z['next_bonds'][:, 3]*z['bond_price']-z['collateral']*P*abs(z['h'][:, 2]),
        arrivals.min(1), use.min(1)])
    if m.storage:
        floor = np.minimum(floor, 1.+np.minimum(start, end).min(1))
    peak = np.maximum.reduce([abs(v) for v in errors.values()])
    require(np.isfinite(peak).all() and np.isfinite(floor).all(), 'Nonfinite allocation')
    return dict(errors=errors, error=allocation, peak=peak, floor=floor, due=due, U=U,
                adjust_i=adjust_i, dJ=dj, entry=entry, changes=changes, rent=rent,
                net_mc=p.m_bar+unit_mc-m.theta*m.xi*mismatch, gain=gain, prepaid=prepaid,
                pressure=pressure, end=end, use=use, unit=unit)


def check_model(m):
    require(m.base_model.ns == 25 and m.ns == 25+2*int(m.storage) and m.npositive == 24
            and m.nu == 26 and m.l == 2 and m.interior and m.carry and not m.delayed,
            'Feed states and interior operating regime')
    require(m.eps.shape == (16, 4) and np.all(abs(m.eps) == 1) and np.all(m.prob == 1./16)
            and len(np.unique(m.eps, axis=0)) == 16 and
            tuple(m.p.shock_names) == ('z_omega', 'z_m', 'z_pj', 'z_kappa') and
            tuple(m.p.shock_scales) == (.0025, .01, .01, .01)
            and (m.now, m.later, m.end) == (.25, .5, .25), 'Four primitive innovations')
    close(m.kR, m.c0.spot, 1.e-13)
    close(m.kB, m.c0.spot, 1.e-13)
    close(m.factor, 4., 1.e-13)
    close(m.ded, m.tau*m.c0.commitment*(1-m.e+m.e/m.p.inventory_survival)/m.c0.q, 1.e-13)
    close(max(abs(m.feed0-(m.shares-m.ded*m.mix)[:2]*m.c0.q)), 0., 1.e-13)


def branches(m, x, z, y, f, cur, child):
    """All 16 branches. Use the same state coordinates for policy, flow and transition."""
    p, n = m.p, len(m.prob)
    require(y.shape == (len(x), n, m.ns) and np.isfinite(y).all(), 'State support')
    controls = {k: v.reshape(len(x), n, *v.shape[1:]) for k, v in f.items()}
    reduced = m.conditions(x, z, controls, False).reshape(len(x), m.nu)
    draw = 4*(x[:, 0]-x[:, 23])
    known = p.shock_persistence[0]*x[:, 0]+.5*draw+x[:, 24]
    incoming = known[:, None]+.0025*m.eps[:, 0]
    for i, xi in enumerate(x):
        sl = slice(i*n, (i+1)*n)
        s, c = native.unpack(m, xi, z, i)
        tree = [Branch(m.prob[j], m.eps[j], *native.unpack(m, y[i, j], f, i*n+j)) for j in range(n)]
        check = evaluate(s, c, tree, p)
        require(not check['domain_errors'], str(check['domain_errors']))
        r = check['residuals'].copy()
        r.update({k: v[i] for k, v in cur['errors'].items()})
        r.update(six_cells=cur['error'][i], six_cells_next=max(child['error'][sl]),
                 raw_reduced=max(abs(reduced[i])), child_ledger=max(child['peak'][sl]),
                 forecast_resource=max(abs(child['errors']['E38.final_resources_redundant_audit'][sl])),
                 settlement=max(abs(z['settlement_error'][i]), max(abs(f['settlement_error'][sl]))))
        for owner in 'WIDF':
            r['next_budget_'+owner] = max(abs(child['errors']['E33.budget_'+owner][sl]))
        r.update(arrival=max(abs(y[i, :, 0]-incoming[i])), known=max(abs(y[i, :, 23]-known[i])),
                 third=max(abs(y[i, :, 24]-.25*draw[i])), innovation=abs(abs(draw[i])-.01))
        for j in range(n):
            key = f'E10_E12_E29_E30.transition_branch_{j}[0]'
            r[key] -= .5*draw[i]+xi[24]
            close(r[key], y[i, j, 0]-incoming[i, j], 1.e-13)
        L, C, due = xi[19], c.commitment, cur['due'][i]
        r['E03.downstream_technology'] = c.output_b-downstream_output(replace(s, commitment_prev=L), c, p)
        r['E25.LC_market'] = (c.q+p.inventory_survival*xi[18]-c.flexible-(1-m.e)*L-c.inventory
                              -m.e*due/p.inventory_survival)
        r['book_transition'] = max(abs(y[i, :, 19]+m.late*y[i, :, 5]-C-m.late*xi[5]))
        for key, idx, value in [('plan', 17, z['planned'][i]), ('stock', 18, c.inventory),
                                ('due', 19, due), ('J', 8, c.investment)]:
            r[key+'_transition'] = max(abs(y[i, :, idx]-value))
        for key, share in [('client', m.tau), ('earmarked', 1-m.tau)]:
            r[key+'_transition'] = max(abs(p.inventory_survival*z[key][i]-share*m.e*y[i, :, 19]))
        w = m.prob[:, None]*p.beta*(f['consumption'][sl]/c.consumption)**(-np.asarray(p.gamma))
        wi, wd = w[:, 1], w[:, 2]
        for j, k in enumerate(ORES):
            if m.storage:
                r['carry_'+k] = max(abs(y[i, :, 25+j]-cur['end'][i, j]))
                r['reserve_euler_'+k] = (cur['pressure'][i, j]+m.kB*cur['end'][i, j]
                                          -wi@child['pressure'][sl, j])
            else:
                r['direct_'+k] = cur['pressure'][i, j]-m.kR*(cur['use'][i, j]-1)
            for t in ('use', 'arrival_foc', 'material_balance', 'no_extra_shock'):
                r['next_'+t+'_'+k] = max(abs(child['errors'][t+'_'+k][sl]))
        for j, k in enumerate(ROUTES):
            r['activation_'+k] = cur['entry'][i, j]-wi@child['changes'][sl, j]
            r['history_'+k] = max(abs(y[i, :, 20+j]-z['a_'+k][i]))
        r['plan_foc'] = wi@(z['planned'][i]-f['q'][sl])
        r['E09.production_foc'] = (c.spot-c.wage/p.al-cur['net_mc'][i]-m.share*cur['U'][i]
            -m.k*(c.q-xi[17])-p.adjustment_q*(c.q-xi[4])+p.adjustment_q*(wi@(f['q'][sl]-c.q)))
        rent = cur['rent'][i]
        dep = 1-p.depreciation
        r['E14.mature_envelope'] = c.wm-rent-dep*(wi@f['shadow'][sl, 0])
        for j, index in enumerate((4, 0)):
            r[f'E14.ramp_envelope_{j}'] = c.wz[j]-p.ramp_weights[j]*rent-dep*(wi@f['shadow'][sl, index])
        r['E15.construction_envelope_1'] -= cur['dJ'][i]
        inv = (p.pj_bar*np.exp(xi[2])+p.chi_j*c.investment+p.congestion*(xi[7]+xi[8])
               +cur['dJ'][i]-wi@f['shadow'][sl, 2])
        r['E16.investment.complementarity'] = c.investment*inv
        r['E16.investment.dual_violation'] = min(0., inv)
        r['investment_interior'] = inv
        gap = (c.spot-m.share*cur['U'][i]+p.storage_linear+p.storage_quadratic*c.inventory
               +cur['adjust_i'][i]-wi@(p.inventory_survival*(f['spot'][sl]+(1-m.share)*child['U'][sl])
                                      +child['adjust_i'][sl]))
        r['stock_interior'] = gap
        r['E24.inventory.dual_violation'] = min(0., gap)
        r['E24.inventory.complementarity'] = gap*c.inventory
        shadow = z['shadow_due'][i]
        r['due_shadow'] = shadow+cur['prepaid'][i]-wd@child['gain'][sl]
        r['E23.procurement_foc'] = (p.adjustment_c*(C-xi[5])-(1-m.late)*shadow
                                    -wd@(m.late*f['shadow_due'][sl]+p.adjustment_c*(f['c'][sl]-C)))
        # Recover the 26 equations in the solver's unscaled coordinates too.
        # E37 uses the CES index raised to 1-epsilon; two portfolio rows are
        # normalized differences, while all three raw futures FOCs remain above.
        em = w.sum(0)
        pay = f['spot'][sl]-c.forward
        price = np.array([w[:, h]@pay for h in (1, 2, 3)])
        relative = price/em[1:]
        rows = np.array([
            (1.+r['E37.CES_price_index'])**(1-p.epsilon)-1., r['E34.labor_supply'],
            -sum(r['E33.budget_'+k] for k in 'WIDF')/z['bond_price'][i],
            r['E09.production_foc'], inv, r['E23.procurement_foc'],
            *(z['bond_price'][i]-em), price[0], *(relative[1:]-relative[0]),
            r['E14.mature_envelope'], r['E15.construction_envelope_0'], r['E15.construction_envelope_1'],
            r['E14.ramp_envelope_0'], r['E14.ramp_envelope_1'], r['plan_foc'], gap, r['due_shadow'],
            *(r['activation_'+k] for k in ROUTES),
            *(r[('reserve_euler_' if m.storage else 'direct_')+k] for k in ORES)])
        r['reduced_crosscheck'] = max(abs(rows-reduced[i]))
        floor = min(cur['floor'][i], min(child['floor'][sl]), check['diagnostics']['collateral_slack'],
                    check['diagnostics']['min_successor_F_net_worth'])
        require(np.isfinite([*r.values(), floor]).all(), 'Nonfinite audit')
        key = max(r, key=lambda k: abs(r[k]))
        forecast = float(m.prob@f['spot'][sl])
        yield dict(raw={k: float(v) for k, v in r.items()}, peak=float(abs(r[key])), binding=key,
                   inventory=float(gap), settlement=float(r['settlement']), floor=float(floor),
                   resource=float(r['E38.final_resources_redundant_audit']), forecast=forecast,
                   premium=float(forecast-c.forward), basis=float(c.forward-c.spot))


def audit(m, x, policy, today=None):
    check_model(m)
    x = np.atleast_2d(x)
    z = policy(x) if today is None else today
    y = m.successors(x, z)
    flat = y.reshape(-1, m.ns)
    f = policy(flat)
    yield from branches(m, x, z, y, f, detail(m, x, z), detail(m, flat, f))


def two_step(m, x, policy, reports=None):
    """Eliminate delivery and ore shadows on the exact 16 x 16 product tree."""
    check_model(m)
    x = np.atleast_2d(x)
    p, n, late = m.p, len(m.prob), m.late
    z = policy(x)
    y = m.successors(x, z).reshape(-1, m.ns)
    f = policy(y)
    nxt = m.successors(y, f)
    w = nxt.reshape(-1, m.ns)
    g = policy(w)
    cur, one, two = detail(m, x, z), detail(m, y, f), detail(m, w, g)
    require(len(w) == len(x)*256, 'Two-period support')

    def discount(owner):
        den = z['consumption'][:, owner, None]
        first = p.beta*m.prob*(f['consumption'][:, owner].reshape(-1, n)/den)**(-p.gamma[owner])
        second = (p.beta**2*np.outer(m.prob, m.prob).ravel()*
                  (g['consumption'][:, owner].reshape(-1, n*n)/den)**(-p.gamma[owner]))
        return first, second

    wd, wd2 = discount(2)
    today = p.adjustment_c*(z['c']-x[:, 5])+(1-late)*cur['prepaid']
    future = (1-late)*one['gain']-late*one['prepaid']+p.adjustment_c*(f['c']-y[:, 5])
    result = (today-(wd*future.reshape(-1, n)).sum(1)
              -late*(wd2*two['gain'].reshape(-1, n*n)).sum(1))
    if reports is not None:
        require(len(x) == 1, 'One prescribed checkpoint')
        # Include every first successor's dynamic residual and every
        # grandchild's static allocation, budgets and physical feasibility.
        checks = list(branches(m, y, f, nxt, g, one, two))
        raw = cur['pressure']-m.kR*(cur['use']-1.)
        if m.storage:
            wi, wi2 = discount(1)
            raw = (cur['pressure']+m.kB*cur['end']+m.kB*(wi@one['end'])-wi2@two['pressure'])
        reports.append(dict(minimum_slack=float(min(cur['floor'][0], min(t['floor'] for t in checks))),
                            allocation_error=float(max(cur['peak'][0], max(t['peak'] for t in checks))),
                            settlement=float(max(abs(v['settlement_error']).max() for v in (z, f, g))),
                            ore_residuals=raw[0].tolist(), ore_peak=float(abs(raw).max())))
    return result


def load_policy(key, path, degree):
    require(key in fj.CASES and path.name == f'order{degree}.npz', 'Policy case or order')
    meta = read(path.with_suffix('.json'))
    check_hashes(meta, fj.FILES)
    require(meta['case'] == fj.CASES[key] and meta['order'] == degree and
            meta['policy_sha256'] == digest(path) and len(meta['history']) == degree-1, 'Policy metadata')
    eng = fj.engine(key)
    m = eng.load(path)
    check_model(m)
    require(m.storage == fj.CASES[key]['storage'] and len(m.real) == degree and
            len(m.hedges) == degree-1, 'Frozen coefficients')
    for a in [*m.real, *m.hedges, m.prepared]:
        a.setflags(write=False)
    return m, prior.pa.qp.frozen_class(eng), meta['policy_sha256']


def link_error(m, series, tape):
    """Re-create each selected branch from the recorded levels, not m.successors()."""
    saved = {}
    high = 0.
    decay = 1.-m.p.depreciation
    for row in series:
        i, t = int(row['path']), int(row['t'])
        require(int(row['sign']) == tape[i, t], 'Archived primitive signs')
        current = np.asarray(json.loads(row['state']))
        if t == 0:
            expected = m.base.copy()
        else:
            x, b = saved[i, t-1]
            draw = 4*(x[0]-x[23])
            known = m.p.shock_persistence[0]*x[0]+.5*draw+x[24]
            expected = np.empty(m.ns)
            expected[:4] = x[:4]*m.p.shock_persistence
            expected[0] = known
            expected[4:11] = [b['q'], b['c'], decay*(x[6]+x[10]), x[8], b['j'], x[7], decay*x[9]]
            expected[11:17] = [b['bond_W'], b['bond_I'], b['bond_D'],
                               b['position_I'], b['position_D'], b['forward']]
            expected[17:25] = [b['planned'], b['inv'], (1-m.late)*b['c']+m.late*x[5],
                               b['a_sc'], b['a_mica'], b['a_salt'], known, .25*draw]
            if m.storage:
                expected[25:] = [x[25+j]+b['arrivals_'+k]-b['use_'+k] for j, k in enumerate(ORES)]
        expected[:4] += m.eps[tape[i, t]]*m.p.shock_scales
        require(current.shape == expected.shape and np.isfinite(current-expected).all(), 'Archived state')
        high = max(high, float(abs(current-expected).max()))
        saved[i, t] = current, row
    return high


def driver(degree=5):
    require(degree in (5, 6), 'Registered full-path degree')
    mod = prior.driver()
    mod.FILES, mod.PLAN, mod.rd = FILES, dict(PLAN, order=degree), SimpleNamespace(CASES=fj.CASES)
    base = mod.au.replay
    fields = [*mod.au.FIELDS, *FIELDS]
    require(len(set(fields)) == len(fields), 'Archive columns')
    gate = mod.passed

    def passed(record):
        return (gate(record) and all(g['state_link'] <= PLAN['limit'] for g in record['groups'].values())
                and all(t['minimum_slack'] > 0 and max(t['allocation_error'], t['ore_peak']) <= PLAN['limit']
                        and t['settlement'] <= PLAN['settlement'] for t in record['direct']))

    def replay():
        r = base()
        require(r.PLAN['direct'] == PLAN['checks'] and r.PLAN['limit'] == PLAN['limit']
                and r.PLAN['settlement'] == PLAN['settlement'], 'Inherited gates')
        r.FIELDS = fields
        run, evaluate_batch = r.follow, r.evaluate
        r.au = SimpleNamespace(audit=audit, two_step=two_step)

        def evaluate_rows(m, policy, x):
            z, reports = evaluate_batch(m, policy, x)
            return attach(m, z), reports

        def follow(m, f, name, initial, tape, series, direct):
            start, old, reports = len(direct), len(series), []
            r.au.two_step = lambda m, x, policy: two_step(m, x, policy, reports)
            try:
                status = run(m, f, name, initial, tape, series, direct)
            finally:
                r.au.two_step = two_step
            for item, extra in zip(direct[start:], reports, strict=True):
                item.update(extra)
            status['state_link'] = link_error(m, series[old:], tape)
            return status

        r.follow, r.evaluate = follow, evaluate_rows
        return r

    def frozen(key, root, unused):
        path = root/key/f'order{degree}.npz'
        m, wrapper, sha = load_policy(key, path, degree)
        mod.oi = SimpleNamespace(op=SimpleNamespace(au=SimpleNamespace(rat=SimpleNamespace(Frozen=wrapper))))
        return m, path, sha

    mod.au.replay, mod.au.FIELDS, mod.frozen, mod.passed = replay, fields, frozen, passed
    return mod


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--key', choices=fj.CASES, required=True)
    p.add_argument('--degree', type=int, choices=[5, 6], default=5)
    for arg in ('root', 'out'):
        p.add_argument('--'+arg, type=Path, required=True)
    args = p.parse_args()
    driver(args.degree).replay(args.key, args.root, None, args.out)
