"""Independent node ledger for section 372. No recovery or policy calls.

Reconstruct real bills from physical volumes, transfers from dated receipts,
and scarcity rents only in the marginal conditions and the processing invoice.
The six non-strict constraints have their own primal/dual diagnostics.
"""
from pathlib import Path

import numpy as np

from .record import require

ROUTES = ('sc', 'mica', 'salt')
COLUMNS = tuple(owner+'_'+k for owner in ('own', 'toll') for k in ROUTES)
FILES = [Path(__file__).resolve()]


def complementarity(slack, dual):
    """All entries are in original units. A zero slack is allowed."""
    require(slack.shape == dual.shape == (len(slack), 6), 'Six matching capacity pairs')
    return {name+'_'+k: v[:, j] for name, v in (
        ('min', np.minimum(slack, dual)),
        ('primal_negative', np.minimum(slack, 0.)),
        ('dual_negative', np.minimum(dual, 0.)),
        ('product', slack*dual)) for j, k in enumerate(COLUMNS)}


def detail(tree, x, z):
    """Return named errors, strict margins, six slacks/duals and node diagnostics."""
    m = tree.m.base if tree.extra else tree.m
    n = len(x)
    dual = np.asarray(z['mult'])
    require(n > 0 and x.shape == (n, 27 + int(tree.extra)) and m.ns == 27 and
            dual.shape == (n, 6) and np.isrealobj(x) and np.isrealobj(dual) and
            m.storage and m.factor == 4. and getattr(m, 'link', 0.) == 0.,
            'Real common-family states, six absolute multipliers and carried feed')
    require(np.isfinite(dual).all() and np.isfinite(x).all(), 'Finite states and duals')
    p = m.p
    lam, psi = dual[:, :3], dual[:, 3:]
    Q, T, P, J, C, I = (z[k] for k in ('q', 'toll', 'spot', 'j', 'c', 'inv'))
    K = x[:, 6] + x[:, 9:11] @ p.ramp_weights
    a, toll, total = [np.column_stack([z[key+'_'+k] for k in ROUTES])
                      for key in ('a', 'toll', 'q')]
    own = total-toll
    old = p.inventory_survival*x[:, 18]
    L = x[:, 19]
    due = (1-m.late)*C + m.late*x[:, 5]
    fresh, early = (1-m.e)*L, m.e*due/p.inventory_survival
    batch = fresh+early
    client, pledged = m.tau*early, (1-m.tau)*early
    shipped = Q+old-I
    urgency = m.share*(shipped-early)-old
    rush = np.maximum(0., urgency)
    U = m.u*rush
    mismatch = T-m.theta*Q
    dm = p.m_bar*np.expm1(x[:, 1])
    material = p.m_bar+dm

    # Physical slots are separate even if the line is shared. Do not use
    # reported spare capacity or the submitted marginal cost in the check.
    ded = m.tau*m.c0.commitment*(1-m.e+m.e/p.inventory_survival)/m.c0.q
    reserved = ded*m.mix
    other = m.shares-reserved
    unit = other[:2]*m.c0.q
    require(abs(ded-m.ded) < 1.e-13 and min(unit) > 0 and
            max(abs(other-m.other)) < 1.e-13 and max(abs(unit-m.feed0)) < 1.e-13 and
            max(abs(m.expo-1.)) < 1.e-13 and max(abs(m.slopes-m.curve)) < 1.e-13,
            'Baseline shares and cell units')
    own_cap, toll_cap = a*other, a*reserved
    require(min(K.min(), L.min(), own_cap.min(), toll_cap.min()) > 0., 'Positive divisors')
    slack = np.column_stack([m.usable*own_cap-own, m.usable*toll_cap-toll])
    errors = complementarity(slack, dual)
    if 'space' in z:
        require(z['space'].shape == slack.shape, 'Reported cell capacities')
        errors.update({'space_'+k: z['space'][:, j]-slack[:, j] for j, k in enumerate(COLUMNS)})

    # Arrival pressure follows the physical purchase decision. Only self-owned
    # spodumene and mica consume a balance. Reprice both reserve penalties.
    start, buy = x[:, 25:27], z['raw_buy']
    use = own[:, :2]/unit
    end = start + buy - use
    pressure = m.kR*(buy-1.)
    fee = .5*(m.kR*(buy-1.)**2 + m.kB*end**2) @ unit
    r0 = m.c0.q/m.A
    mu = p.alpha_q*r0**m.b

    def cell(volume, cap, slope):
        gap = volume/cap-r0
        mc = mu+slope*gap+dm[:, None]
        bill = cap*(mu*r0/(1+m.b)+mu*gap+.5*slope*gap**2)+volume*dm[:, None]
        return mc, bill, (bill-volume*mc)/cap

    pure, own_bill, own_entry = cell(own, own_cap, m.slopes)
    toll_mc, toll_bill, toll_entry = cell(toll, toll_cap, mu*m.b/r0)
    augmented = pure+lam
    augmented[:, :2] += pressure
    unit_mc = augmented[:, 2]
    derivative = (toll_mc+psi) @ m.mix - unit_mc
    g = derivative+m.xi*mismatch
    processing = P-.5*material+g
    point = P+m.tau*g
    advance = point-m.share*U+p.storage_linear

    # A second check uses the unconstrained allocation at fixed total own
    # production. Its bill has neither input wedges nor capacity rents.
    h = own_cap/m.slopes
    pre_mc = mu+dm+(Q-T-r0*own_cap.sum(1))/h.sum(1)
    weighted = ((h*lam).sum(1)+(h[:, :2]*pressure).sum(1))/h.sum(1)
    pre = own_cap*r0+h*(pre_mc-dm-mu)[:, None]
    dispatch = (own_bill-cell(pre, own_cap, m.slopes)[1]).sum(1)
    op = m.cscale*K[:, None]*(a/K[:, None])**m.eta/m.eta
    changes = m.chi*(a-x[:, 20:23])/K[:, None]
    adjust = .5*changes*(a-x[:, 20:23])
    entry = ((other*own_entry+reserved*toll_entry-m.usable*(other*lam+reserved*psi))/m.shares
             + m.eta*op/a + changes)
    rent = (((m.eta-1)*op + adjust) @ m.shares)/K
    line = (own_bill+toll_bill).sum(1)+(op+adjust) @ m.shares+fee-dm*Q
    cq = material*Q+line+.5*p.adjustment_q*(Q-x[:, 4])**2
    ref = p.alpha_q*(Q/K)**p.nu_q
    first_mc = p.alpha_q*(Q/a[:, 0])**m.b
    ref_bill = Q*first_mc/(1+m.b)+op[:, 0]+adjust[:, 0]
    ref_rent = ((m.eta-1)*op[:, 0]+adjust[:, 0])/K
    dj = m.change*(J-x[:, 8])
    cj = J*(p.pj_bar*np.exp(x[:, 2])+.5*p.chi_j*J+p.congestion*x[:, 7:9].sum(1))+.5*dj*(J-x[:, 8])
    ac = .5*p.adjustment_c*(C-x[:, 5])**2
    extra = .5*(m.u*rush**2+m.k*(Q-x[:, 17])**2+m.xi*mismatch**2)
    storage = p.storage_linear*I+.5*p.storage_quadratic*I**2
    adjust_i = m.factor*m.c0.spot/m.c0.q*(I-x[:, 18])
    stock = .5*adjust_i*(I-x[:, 18])
    custody = p.storage_linear*early

    # Only current flexible receipts and newly invoiced batches are paid.
    sales = P*(z['ds']+(1-m.tau)*fresh)+(P-m.share*U)*pledged
    services = processing*m.tau*fresh+(processing-m.share*U)*client
    transfer = sales+services+.5*material*T
    bonds = np.column_stack((x[:, 11:14], -x[:, 11:14].sum(1)))
    old_h = np.column_stack((x[:, 14:16], -x[:, 14:16].sum(1)))
    payout = old_h*(P-x[:, 16])[:, None]
    cash = z['consumption']+z['next_bonds']*z['bond_price'][:, None]-bonds
    cash[:, 0] -= z['w']*z['nw']
    cash[:, 1] += z['w']*Q/p.al+cq+cj+storage+stock+extra-transfer-payout[:, 0]
    cash[:, 2] += z['w']*z['nd']+transfer+custody+ac-z['pb']*z['yb']-payout[:, 1]
    cash[:, 3] -= payout[:, 2]
    resource = z['output']-z['consumption'].sum(1)-cq-cj-ac-storage-stock-extra-custody
    expected = dict(due=L, due_next=due, batch_new=batch, committed_own=batch-T, own=Q-T,
                    unassigned=Q-batch, earmarked=pledged, client=client, physical=I+early,
                    delivered=shipped, physical_delivery=z['ds']+L, m=material, capacity=K,
                    active=a@m.shares, chosen=a[:, 0], activation=entry[:, 0], changing=changes[:, 0],
                    U=U, hurry=rush, deviation=Q-x[:, 17], fee=processing, seg_fee=derivative,
                    charge=g, point_price=point, advance_price=advance, raw_cost=fee,
                    raw_dispatch=dispatch, raw_raise=weighted, extra=extra, storage=storage,
                    ac=ac, cq=cq, cj=cj, line_expense=line, dJ=dj, adjustment=stock, adjust_deriv=adjust_i,
                    delta_MC=unit_mc-dm-ref, delta_rent=rent-p.nu_q/(1+p.nu_q)*ref*Q/K,
                    dispatch_mc=unit_mc-dm-first_mc, dispatch_cost=line-ref_bill,
                    dispatch_rent=rent-ref_rent, stock_change=I-x[:, 18],
                    joint_bill=np.zeros(n), extra_plan_mc=np.zeros(n),
                    total_adjustment=.5*m.k*(Q-x[:, 17])**2+stock)
    margins = dict(urgency=urgency, residual=(1-m.share)*(shipped-early)-m.tau*fresh,
                   fresh=fresh, early=early, client=client, pledged=pledged, toll=T,
                   committed_own=batch-T, unassigned=Q-batch, net_fee=processing-m.share*U,
                   net_spot=P-m.share*U, inv=I, planned=z['planned'], ds=z['ds'], j=J, c=C,
                   collateral=z['next_bonds'][:, 3]*z['bond_price']-z['collateral']*P*abs(z['h'][:, 2]))
    flow, service = z['ds'], 1.
    if tree.extra:
        b = z['down']
        change = b-x[:, -1]
        flow = z['ds']-change
        service = (b/tree.m.B)**tree.m.kappa
        handling = .5*tree.m.K*change**2
        cash[:, 2] += handling
        resource -= handling
        expected.update(handling=handling, carry_price=P+tree.m.K*change)
        errors.update(use=flow-z['use'], throughput=Q+old+m.e*L+x[:, -1]-z['use']-L-z['physical']-b)
        margins.update(use=flow, down=b)

    errors.update({'ledger_'+k: z[k]-v for k, v in expected.items()})
    errors.update(toll_rule=T-m.tau*batch, own_total=own.sum(1)+T-Q,
                  raw_cost_equal=unit_mc-pre_mc-weighted,
                  own_stock=own.sum(1)+old-I-pledged-z['ds']-(1-m.tau)*fresh,
                  toll_stock=T-client-m.tau*fresh, total_stock=Q+old+m.e*L-z['ds']-L-z['physical'],
                  invoice=transfer+custody-P*z['ds']-point*fresh-advance*early,
                  tech=z['yb']-p.ab*p.fixed_factor**p.phi*z['nd']**p.labor_share*
                  flow**p.alpha_s*L**p.alpha_c*service,
                  labor=z['w']*z['nd']-p.labor_share*z['pb']*z['yb'],
                  flex=P*flow-p.alpha_s*z['pb']*z['yb'],
                  bond_ledger=z['bond_price']*z['raw_bond_sum']+cash.sum(1),
                  settlement_zero=payout.sum(1), bonds_zero=z['next_bonds'].sum(1),
                  position_zero=z['h'].sum(1))
    for j, k in enumerate(ROUTES):
        errors['toll_split_'+k] = toll[:, j]-T*m.mix[j]
        errors['capacity_'+k] = z['feed_'+k]-m.usable*(other[j]+reserved[j])*a[:, j]
        errors['own_rate_'+k] = z['raw_rate'][:, j]-own[:, j]/own_cap[:, j]
        errors['marginal_'+k] = augmented[:, j]-unit_mc
        errors['entry_'+k] = z['entry_'+k]-entry[:, j]
        errors['change_'+k] = z['change_'+k]-changes[:, j]
        margins['own_'+k], margins['toll_'+k] = own[:, j], toll[:, j]
        margins['unused_'+k], margins['material_'+k] = K-a[:, j], material
    for j, k in enumerate(ROUTES[:2]):
        errors['no_extra_shock_'+k] = z['raw_loss'][:, j]
        errors['use_'+k] = z['raw_use'][:, j]-use[:, j]
        errors['opening_'+k] = z['raw_start'][:, j]-start[:, j]
        errors['reserve_'+k] = z['raw_end'][:, j]-end[:, j]
        errors['material_balance_'+k] = (z['raw_start'][:, j]+buy[:, j]-
                                         z['raw_use'][:, j]-z['raw_end'][:, j])
        errors['arrival_foc_'+k] = z['raw_rho'][:, j]-pressure[:, j]
        margins['arrival_'+k], margins['use_'+k] = buy[:, j], use[:, j]
        margins['old_feed_'+k], margins['new_feed_'+k] = 1.+start[:, j], 1.+end[:, j]
    for j, owner in enumerate('WIDF'):
        errors['E33.budget_'+owner] = cash[:, j]
        margins['consumption_'+owner] = z['consumption'][:, j]
        if j < 3:
            margins['debt_'+owner] = z['next_bonds'][:, j]-p.debt_floors[j]
    errors['E38.final_resources_redundant_audit'] = resource
    floor = np.minimum.reduce(list(margins.values()))
    acc = np.maximum.reduce([np.abs(v) for v in errors.values()])
    settle = abs(errors['settlement_zero'])
    require(np.isfinite(acc).all() and np.isfinite(floor).all(), 'Finite accounts')
    return dict(acc=acc, floor=floor, settle=settle, errors=errors, margins=margins,
                slack=slack, dual=dual)


def books(tree, x, z):
    d = detail(tree, x, z)
    return d['acc'], d['floor'], d['settle']


def first(d):
    """First failing local node, including all names outside their actual gate."""
    bad = np.flatnonzero((d['acc'] > 1.e-8) | (d['floor'] <= 0.) | (d['settle'] > 1.e-12))
    if not len(bad):
        return None
    i = int(bad[0])
    return dict(row=i, errors={k: float(v[i]) for k, v in d['errors'].items()
                               if abs(v[i]) > (1.e-12 if k == 'settlement_zero' else 1.e-8)},
                margins={k: float(v[i]) for k, v in d['margins'].items() if v[i] <= 0.})
