"""Independent six-cell ledger adapted from feed_audit.detail (section 145).

An announced productivity change applies only to self-run SC hours. The
receipt limit is independently audited by complementarity as in section 193.
"""
from pathlib import Path

import numpy as np

from . import sc_entry as se, duration_read as dr
from .record import require

FILES = list(dict.fromkeys([*se.FILES,*dr.FILES,Path(__file__).resolve()]))
a = se.sp.rp.fp.a
ROUTES,ORES = a.ROUTES,a.ORES
receipt_errors = dr.receipt_errors


def detail(m, x, z, calendar):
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
    boost,ceiling = calendar
    self_share = m.shares-reserved
    unit0 = self_share[:2]*m.c0.q
    # Count the extra slots in throughput and the return to opening a
    # line, not in the cost weight of a line or the numeraire of feed.
    self_share[0] *= 1.+boost
    own_cap, toll_cap = a*self_share, a*reserved
    require(min(own_cap.min(), toll_cap.min(), K.min(), L.min()) > 0., 'Production denominator')
    unit = unit0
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
        errors['capacity_'+k] = z['feed_'+k]-m.usable*(self_share[j]+reserved[j])*a[:, j]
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
    if ceiling is not None:
        errors.update(receipt_errors(arrivals[:,0],pressure[:,0],m.kR,ceiling))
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
