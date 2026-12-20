"""Independent accounts, primitive conditions and dated physical deliveries for batch.py."""
from dataclasses import replace
from pathlib import Path

import numpy as np

from model.dsge.economy import downstream_output, real_costs
from model.dsge.shocks import mappings
from model.dsge.state import Branch
from model.dsge.residuals import evaluate

from . import batch, operations_audit as prior
from .record import require

FILES = [*batch.FILES, Path(prior.__file__).resolve(), Path(__file__).resolve()]


def audit(m, x, policy, today=None):
    """The incoming state carries both the order placed last month and today's due."""
    p = m.p
    a, d, tau, late = p.inventory_survival, m.share, m.tau, m.late
    z = policy(x) if today is None else today
    nxt = m.successors(x, z)
    future = policy(nxt.reshape(-1, m.ns))
    for i, xi in enumerate(x):
        s, c = prior.unpack(m, xi, z, i)
        sl = slice(i*16, (i+1)*16)
        bn = [Branch(prob, eps, *prior.unpack(m, nxt[i, j], future, 16*i+j))
              for j, (prob, eps) in enumerate(zip(m.prob, m.eps, strict=True))]
        answer = evaluate(s, c, bn, p)
        require(not answer['domain_errors'], str(answer['domain_errors']))
        r = answer['residuals'].copy()
        if m.notice:
            signal = replace(s, z=np.r_[xi[-1],s.z[1:]])
            w = mappings(signal, p)['omega']
            r['E37.CES_demand_0'] = c.output_0-(1-w)*c.price_0**-p.epsilon*c.output
            r['E37.CES_demand_B'] = c.output_b-w*c.price_b**-p.epsilon*c.output
            t = 1-p.epsilon
            r['E37.CES_price_index'] = ((1-w)*c.price_0**t+w*c.price_b**t)**(1/t)-1
            r['news'] = np.max(abs(nxt[i, :, -1]-xi[0]))
        L, O, prev = xi[19], c.commitment, s.commitment_prev
        r['E03.downstream_technology'] = c.output_b-downstream_output(replace(s, commitment_prev=L), c, p)
        V = c.q+a*s.inventory_prev-c.inventory
        T = z['toll'][i]
        own = c.q-T
        A = d*V-a*s.inventory_prev
        rush = m.u*max(A, 0.)
        material = .5*mappings(s, p)['m']
        fee = z['fee'][i]
        mix = T-m.theta*c.q
        r['processing_market'] = T-tau*L
        r['processing_foc'] = fee+material-c.spot-m.xi*mix
        r['E09.production_foc'] += m.theta*m.xi*mix-d*rush-m.k*(c.q-xi[17])
        r['E25.LC_market'] = own+a*s.inventory_prev-c.inventory-c.flexible-(L-T)
        due = (1-late)*O+late*prev
        r['due_transition'] = np.max(abs(nxt[i, :, 19]-due))
        r['book_flow'] = L+late*prev+O-L-z['open_book'][i]
        r['book_transition'] = np.max(abs(nxt[i, :, 19]+late*O-z['open_book'][i]))
        r['plan_transition'] = np.max(abs(nxt[i, :, 17]-z['planned'][i]))
        r['stock_transition'] = np.max(abs(nxt[i, :, 18]-c.inventory))
        wi, wd = [np.array([b.probability*p.beta*(b.choice.consumption[k]/c.consumption[k])**-p.gamma[k]
                            for b in bn]) for k in (1,2)]
        r['plan_foc'] = wi@[z['planned'][i]-b.choice.q for b in bn]
        q1 = np.array([b.choice.q for b in bn])
        p1 = np.array([b.choice.spot for b in bn])
        v1 = q1 + a*c.inventory - np.array([b.choice.inventory for b in bn])
        A1 = d*v1-a*c.inventory
        u = z['shadow_due'][i]
        g1 = np.array([p.alpha_c*b.choice.price_b*b.choice.output_b/due for b in bn])
        r['due_shadow'] = u-wd@(g1-p1-tau*m.xi*(tau*due-m.theta*q1))
        r['E23.procurement_foc'] = (p.adjustment_c*(O-prev)-(1-late)*u -
            wd@(late*future['shadow_due'][sl]+p.adjustment_c*(np.array([b.choice.commitment for b in bn])-O)))
        gap = c.spot-d*rush+p.storage_linear+p.storage_quadratic*c.inventory
        gap -= a*(wi@(p1+(1-d)*m.u*np.maximum(0., A1)))
        r['E24.inventory.dual_violation'] = min(gap, 0.)
        r['E24.inventory.complementarity'] = gap*c.inventory
        r['stock_interior'] = gap
        # Recover gross bills independently, without using the net transfers in recover().
        costs = real_costs(s, c, p)
        operating = (m.u*max(0., A)**2 + m.k*(c.q-xi[17])**2 + m.xi*mix**2)/2
        use = c.consumption+c.next_bonds/c.gross_rate-s.bonds
        settlement = s.old_positions*(c.spot-s.old_forward)
        r['E33.budget_I'] = (use[1]+c.wage*c.q/p.al+costs['production']-material*T+
            costs['construction']+costs['storage']+operating-c.spot*(V-T)-fee*T-settlement[0])
        r['E33.budget_D'] = (use[2]+c.wage*c.labor_d+c.spot*(c.flexible+L-T)+
            (fee+material)*T+costs['procurement']-c.price_b*c.output_b-settlement[1])
        r['E38.final_resources_redundant_audit'] -= operating
        r['settlement'] = max(z.get('settlement_error',np.zeros(len(x)))[i],
                              future.get('settlement_error',np.zeros(16*len(x)))[sl].max())
        for key, source in [('due',L),('due_next',due),('own',own),('sales',V-T),('delivered',V),
                            ('mix_cost',operating-z['extra'][i])]:
            r['ledger_'+key] = z[key][i]-source
        floor = min(own, np.min(q1-tau*due), (1-d)*V-T, np.min((1-d)*v1-tau*due),
                    c.inventory, min(l.choice.inventory for l in bn), A, A1.min(), L, due, fee,
                    future['fee'][sl].min(), z['planned'][i], future['planned'][sl].min(),
                    answer['diagnostics']['collateral_slack'], answer['diagnostics']['min_successor_F_net_worth'])
        for obj, idx in [(z, slice(i,i+1)), (future, sl)]:
            floor = min(floor, np.min(obj['capacity'][idx]-obj['q'][idx]),
                        np.min(obj['next_bonds'][idx,:3]-p.debt_floors),
                        np.min(obj['bond_price'][idx]*obj['next_bonds'][idx,3] -
                               obj['collateral'][idx]*obj['spot'][idx]*abs(obj['h'][idx,2])),
                        np.min(obj['consumption'][idx]), np.min(obj['ds'][idx]), np.min(obj['j'][idx]))
        require(np.isfinite([*r.values(),floor]).all(), 'Non-finite certificate')
        name = max(r, key=lambda k:abs(r[k]))
        yield dict(peak=float(abs(r[name])), binding=name, floor=float(floor),
                   inventory=float(gap), settlement=float(r['settlement']),
                   resource=float(r['E38.final_resources_redundant_audit']),
                   raw={k:float(v) for k,v in r.items()})


def two_step(m, x, policy):
    """Eliminate both shadow terms by enumerating the two successive kernels."""
    x = np.atleast_2d(x)
    z = policy(x)
    y = m.successors(x, z).reshape(-1, m.ns)
    f = policy(y)
    h = m.successors(y, f).reshape(-1, m.ns)
    g = policy(h)
    p = m.p
    def margin(v, due):
        return p.alpha_c*v['pb']*v['yb']/due-v['spot']-m.tau*m.xi*(m.tau*due-m.theta*v['q'])
    c = z['consumption'][:, None, 2]
    w = m.prob*p.beta*(f['consumption'][:,2].reshape(-1,16)/c)**-p.gamma[2]
    w2 = np.outer(m.prob,m.prob).ravel()*p.beta**2*(g['consumption'][:,2].reshape(-1,256)/c)**-p.gamma[2]
    net1 = (1-m.late)*margin(f,y[:,19]).reshape(-1,16)
    net1 += p.adjustment_c*(f['c'].reshape(-1,16)-z['c'][:,None])
    net2 = m.late*margin(g,h[:,19]).reshape(-1,256)
    return p.adjustment_c*(z['c']-x[:,5])-np.sum(w*net1,1)-np.sum(w2*net2,1)
