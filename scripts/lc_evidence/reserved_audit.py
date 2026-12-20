"""Independent dated cash flows, custody, physical stocks and original residuals for reserved."""
from dataclasses import replace
from pathlib import Path

import numpy as np

from model.dsge.economy import downstream_output, real_costs
from model.dsge.residuals import evaluate
from model.dsge.shocks import mappings
from model.dsge.state import Branch

from . import reserved, operations_audit as prior
from .record import require

FILES = [*reserved.FILES, Path(prior.__file__).resolve(), Path(__file__).resolve()]


def amounts(m, x, z):
    """Date t uses L. The additional production is for t+1, including losses.

    Compute all prices and quantities without consuming the solver's reconstructed
    fee, due, delivery, inventory split, emergency production or processing costs.
    """
    p, a, d = m.p, m.p.inventory_survival, m.share
    L = x[:, 19]
    L1 = (1-m.late)*z['c']+m.late*x[:, 5]
    E = m.e*L1/a
    fresh = (1-m.e)*L
    today = z['ds']+fresh
    V = z['q']+a*x[:, 18]-z['inv']
    normal, H = m.tau*fresh, m.tau*E
    T = normal+H
    mix = T-m.theta*z['q']
    premium = m.xi*mix
    # Start from physical production and stocks, not the net-cash-flow account.
    A = d*(V-E)-a*x[:, 18]
    hurry = np.maximum(0., A)
    R = m.u*hurry
    mat = .5*p.m_bar*np.exp(x[:, 1])
    fee = z['spot']-mat+premium
    Ppre = z['spot']-d*R
    value = p.alpha_c*z['pb']*z['yb']/L
    marginal = value-(1-m.e)*((1-m.tau)*z['spot']+m.tau*(fee+mat))
    prepaid = m.e/a*((1-m.tau)*Ppre+m.tau*(fee-d*R+mat)+p.storage_linear)
    extra = .5*(m.u*hurry**2+m.xi*mix**2+m.k*(z['q']-x[:, 17])**2)
    return dict(due=L, due_next=L1, E=E, B=(1-m.tau)*E, H=H, ordinary=fresh,
                today=today, V=V, normal=normal, T=T, mix=mix, premium=premium,
                A=A, hurry=hurry, R=R, mat=mat, fee=fee, Ppre=Ppre, extra=extra,
                marginal=marginal, prepaid=prepaid)


def ledger(m, x, z, v):
    """These equalities are required even for a route with zero assigned volume."""
    a = m.p.inventory_survival
    expected = dict(due=v['due'], due_next=v['due_next'], own=z['q']-v['T'], toll=v['T'],
                    earmarked=v['B'], client=v['H'], physical=z['inv']+v['E'],
                    delivered=v['V'], fee=v['fee'], charge=v['premium'],
                    U=v['R'], hurry=v['hurry'], extra=v['extra'],
                    ac=.5*m.p.adjustment_c*(z['c']-x[:, 5])**2)
    result = {'ledger_'+k: z[k]-s for k, s in expected.items()}
    result['physical_supply'] = (z['q']+a*x[:, 18]+m.e*x[:, 19]
                                 -z['ds']-x[:, 19]-z['physical'])
    result['earmarked_release'] = a*z['earmarked']-(1-m.tau)*m.e*v['due_next']
    result['client_release'] = a*z['client']-m.tau*m.e*v['due_next']
    result['ordinary_stock'] = z['own']+a*x[:, 18]-z['inv']-z['earmarked']-v['today']+v['normal']
    result['processing_stock'] = z['toll']-z['client']-v['normal']
    if not m.interior:
        result['corner_inventory'] = z['inv']
    return result


def margin(m, z, v):
    """Exclude only predetermined zero lanes from the positive slack test."""
    p = m.p
    checks = [z['q']-v['T'], z['q']-v['E']-v['normal'], v['A'],
              (1-m.share)*v['today']-v['normal'], v['due'], v['due_next'],
              z['planned'], z['capacity']-z['q'], z['ds'], z['j'], z['c'],
              np.min(z['next_bonds'][:, :3]-p.debt_floors, axis=1),
              z['bond_price']*z['next_bonds'][:, 3]-z['collateral']*z['spot']*abs(z['h'][:, 2]),
              np.min(z['consumption'], axis=1)]
    if m.interior:
        checks.append(z['inv'])
    if m.e < 1:
        checks.append(v['ordinary'])
        if m.tau:
            checks.extend([v['normal'], v['fee']])
    if m.e:
        if m.tau < 1:
            checks.extend([v['B'], v['Ppre']])
        if m.tau:
            checks.extend([v['H'], v['fee']-m.share*v['R']])
    return np.minimum.reduce(checks)


def audit(m, x, policy, today=None):
    """Check one full kernel per state, with the same policy for all decisions."""
    x = np.atleast_2d(x)
    p, a, d = m.p, m.p.inventory_survival, m.share
    z = policy(x) if today is None else today
    nxt = m.successors(x, z)
    flat = nxt.reshape(-1, m.ns)
    f = policy(flat)
    v, v1 = amounts(m, x, z), amounts(m, flat, f)
    entries, future = ledger(m, x, z, v), ledger(m, flat, f, v1)
    floor0, floor1 = margin(m, z, v), margin(m, f, v1)
    n = len(m.prob)
    for i, xi in enumerate(x):
        s, c = prior.unpack(m, xi, z, i)
        sl = slice(n*i, n*(i+1))
        branches = [Branch(prob, eps, *prior.unpack(m, nxt[i, j], f, n*i+j))
                    for j, (prob, eps) in enumerate(zip(m.prob, m.eps, strict=True))]
        check = evaluate(s, c, branches, p)
        require(not check['domain_errors'], str(check['domain_errors']))
        r = check['residuals'].copy()
        if m.notice:
            signal = replace(s, z=np.r_[xi[-1], s.z[1:]])
            omega = mappings(signal, p)['omega']
            r['E37.CES_demand_0'] = c.output_0-(1-omega)*c.price_0**-p.epsilon*c.output
            r['E37.CES_demand_B'] = c.output_b-omega*c.price_b**-p.epsilon*c.output
            t = 1-p.epsilon
            r['E37.CES_price_index'] = ((1-omega)*c.price_0**t+omega*c.price_b**t)**(1/t)-1
            r['news'] = max(abs(nxt[i, :, -1]-xi[0]))
        r.update({k: w[i] for k, w in entries.items()})
        r['future_accounts'] = max(np.max(abs(w[sl])) for w in future.values())
        L, O, prev = xi[19], c.commitment, s.commitment_prev
        due, E = v['due_next'][i], v['E'][i]
        r['E03.downstream_technology'] = c.output_b-downstream_output(replace(s, commitment_prev=L), c, p)
        r['E25.LC_market'] = c.q+a*(s.inventory_prev+m.e*L/a)-c.flexible-L-c.inventory-E
        r['due_transition'] = max(abs(nxt[i, :, 19]-due))
        r['book_flow'] = (L+m.late*prev)+O-L-(due+m.late*O)
        r['book_transition'] = max(abs(nxt[i, :, 19]+m.late*nxt[i, :, 5]-(O+m.late*prev)))
        r['prepaid_transition'] = max(abs(a*(z['earmarked'][i]+z['client'][i])-m.e*nxt[i, :, 19]))
        r['plan_transition'] = max(abs(nxt[i, :, 17]-z['planned'][i]))
        r['stock_transition'] = max(abs(nxt[i, :, 18]-c.inventory))
        T, mat = v['T'][i], v['mat'][i]
        fee, R = z['fee'][i], v['R'][i]
        r['processing_market'] = z['toll'][i]-m.tau*((1-m.e)*L+E)
        r['processing_foc'] = fee+mat-c.spot-m.xi*(z['toll'][i]-m.theta*c.q)
        r['E09.production_foc'] += m.theta*v['premium'][i]-d*R-m.k*(c.q-xi[17])
        wi, wd = [np.array([b.probability*p.beta*(b.choice.consumption[k]/c.consumption[k])**-p.gamma[k]
                            for b in branches]) for k in (1, 2)]
        r['plan_foc'] = wi@(z['planned'][i]-f['q'][sl])
        shadow = z['shadow_due'][i]
        r['due_shadow'] = shadow+v['prepaid'][i]-wd@v1['marginal'][sl]
        r['E23.procurement_foc'] = (p.adjustment_c*(O-prev)-(1-m.late)*shadow
                                    -wd@(m.late*f['shadow_due'][sl]+p.adjustment_c*(f['c'][sl]-O)))
        gap = c.spot-d*R+p.storage_linear+p.storage_quadratic*c.inventory
        gap -= a*(wi@(f['spot'][sl]+(1-d)*v1['R'][sl]))
        r['E24.inventory.dual_violation'] = min(gap, 0.)
        r['E24.inventory.complementarity'] = gap*c.inventory
        r['stock_interior'] = gap if m.interior else c.inventory
        # Separate own-product sales and toll fees. The customer pays the material
        # bill on both processing tranches. Pay the custody resource once, at t.
        ordinary = c.spot*(c.flexible+(1-m.tau)*(1-m.e)*L)
        locked = (c.spot-d*R)*z['earmarked'][i]
        service = fee*v['normal'][i]+(fee-d*R)*z['client'][i]
        bill = ordinary+locked+service
        custody = p.storage_linear*E
        use = c.consumption+c.next_bonds/c.gross_rate-s.bonds
        settlement = s.old_positions*(c.spot-s.old_forward)
        costs = real_costs(s, c, p)
        r['E33.budget_I'] = (use[1]+c.wage*c.q/p.al+costs['production']-mat*T+
                             costs['construction']+costs['storage']+v['extra'][i]-bill-settlement[0])
        r['E33.budget_D'] = (use[2]+c.wage*c.labor_d+bill+mat*T+custody+costs['procurement']
                             -c.price_b*c.output_b-settlement[1])
        r['E38.final_resources_redundant_audit'] -= v['extra'][i]+custody
        r['settlement'] = max(abs(z.get('settlement_error', np.zeros(len(x)))[i]),
                              max(abs(f.get('settlement_error', np.zeros(len(flat)))[sl])))
        floor = min(floor0[i], min(floor1[sl]), check['diagnostics']['collateral_slack'],
                    check['diagnostics']['min_successor_F_net_worth'])
        if not m.interior:
            floor = min(floor, gap)
        require(np.isfinite([*r.values(), floor]).all(), 'Nonfinite audit')
        name = max(r, key=lambda k: abs(r[k]))
        yield dict(peak=float(abs(r[name])), binding=name, floor=float(floor),
                   inventory=float(gap), settlement=float(r['settlement']),
                   resource=float(r['E38.final_resources_redundant_audit']),
                   raw={k: float(v) for k, v in r.items()})


def two_step(m, x, policy):
    """Eliminate shadow values. The second advance invoice is paid at t+1."""
    x = np.atleast_2d(x)
    y = policy(x)
    u = m.successors(x, y).reshape(-1, m.ns)
    f = policy(u)
    v = m.successors(u, f).reshape(-1, m.ns)
    g = policy(v)
    p, k = m.p, len(m.prob)
    w = m.prob*p.beta*(f['consumption'][:, 2].reshape(-1, k)/y['consumption'][:, 2, None])**-p.gamma[2]
    w2 = (np.outer(m.prob, m.prob).ravel()*p.beta**2*
          (g['consumption'][:, 2].reshape(-1, k*k)/y['consumption'][:, 2, None])**-p.gamma[2])
    first, second = amounts(m, u, f), amounts(m, v, g)
    today = p.adjustment_c*(y['c']-x[:, 5])+(1-m.late)*amounts(m, x, y)['prepaid']
    next_gain = ((1-m.late)*first['marginal']-m.late*first['prepaid']
                 +p.adjustment_c*(f['c']-u[:, 5]))
    return (today-np.sum(w*next_gain.reshape(-1, k), axis=1)
            -m.late*np.sum(w2*second['marginal'].reshape(-1, k*k), axis=1))
