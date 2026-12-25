"""#400. Independent terminal marginal projections on top of the streamed #387 audit."""
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import live_deep_verify as common, live_endogenous_leaf as src
from .record import check_hashes, read, require

FILES = list(dict.fromkeys([*common.FILES, *src.FILES, Path(__file__).resolve()]))
T = read(src.DOC)['thresholds']
peak = common.peak


def target(t, x, spot):
    """Apply the excess settlement to wealth just once, then evaluate the tangent."""
    adjustment = (spot-x[:, 16])[:, None]*(x[:, 14:16]-t.h[:2])
    physical = ((x-t.center)/t.m.scale)@t.policy.T
    capital = (adjustment/t.m.scale[12:14])@t.policy[:, 12:14].T
    return physical+capital


def rates(m, q, a, toll, rho, lam):
    """Solve three marginal equalities and one quantity constraint jointly, in level units."""
    n = len(q)
    share = m.shares-m.ded*m.mix
    own = a*share
    K = np.zeros((n, 4, 4))
    K[:, :3, :3] = np.diag(m.slopes)
    K[:, :3, 3] = -1.
    K[:, 3, :3] = own
    b = np.column_stack((-lam, q-toll))
    b[:, :3] += m.slopes*(m.c0.q/m.A)
    b[:, :2] -= rho
    sol = np.linalg.solve(K, b[:, :, None])[:, :, 0]
    return sol[:, :3], sol[:, 3]


def marginal(m, x, z, q, a, dual):
    """Evaluate the actual and the hypothetical production vectors on the same basis.

    The primitive line bill at activity A is A*g(q/A). Its partial at fixed
    processed tonnes is g(r)-r*g'(r). Scarcity rents have no resource charge.
    """
    p = m.p
    tau = m.tau
    r0 = m.c0.q/m.A
    mu = p.alpha_q*r0**m.b
    toll_curve = m.b*mu/r0
    rate = mu*r0/(1.+m.b)
    resource = p.m_bar*np.exp(x[:, 1])
    late = (1.-m.late)*z[:, 2]+m.late*x[:, 5]
    protected = m.e*late/p.inventory_survival
    toll = tau*((1.-m.e)*x[:, 19]+protected)
    inv = z[:, 17]-m.qref
    rushed = m.share*(q-protected-inv)-(1.-m.share)*p.inventory_survival*x[:, 18]
    credit = m.share*m.u*np.maximum(rushed, 0.)
    rho = m.kR*np.log(z[:, 22:24])
    lam, psi = dual[:, :3], dual[:, 3:]
    own_rate, increment = rates(m, q, a, toll, rho, lam)
    toll_rate = toll[:, None]/(m.ded*a)
    unit = mu+resource+increment
    allocated, reserved = m.shares-m.ded*m.mix, m.ded*m.mix
    installed = x[:, 6]+x[:, 9:11]@p.ramp_weights
    scale = a/installed[:, None]
    def per_slot(r, slope, mult):
        return (rate-mu*r0+.5*slope*(r0**2-r**2))-m.usable*mult
    entry = (allocated*per_slot(own_rate, m.slopes, lam)
             +reserved*per_slot(toll_rate, toll_curve, psi))/m.shares
    entry += m.cscale*scale**(m.eta-1.)+m.chi*(a-x[:, 20:23])/installed[:, None]
    charge = ((mu+resource[:, None]+toll_curve*(toll_rate-r0)+psi)@m.mix-unit
              +m.xi*(toll-m.theta*q))
    gross = z[:, 4]-.5*resource+charge
    gap = np.column_stack([a*allocated*(m.usable-own_rate), a*reserved*(m.usable-toll_rate)])
    return dict(mc=unit, entry=entry, gross=gross, net=gross-credit, credit=credit, gap=gap,
                bill=(a*allocated*own_rate).sum(1)+toll-q, rate=own_rate, toll=toll,
                client=toll_rate, volume=a*allocated*own_rate)


def static(m, x, z, q, g):
    """Recover the price index, labor supply and current resource residual."""
    p = m.p
    w, price = z[:, 3], z[:, 4]
    demand = p.omega_bar/(p.omega_bar+(1.-p.omega_bar)*np.exp(-x[:, 0]))
    sales = g['margins']['ds']
    labour_b = (p.labor_share/p.alpha_s)*(price/w)*sales
    volume = p.ab*p.fixed_factor**p.phi*labour_b**p.labor_share*sales**p.alpha_s*x[:, 19]**p.alpha_c
    pb = price*sales/(p.alpha_s*volume)
    output = volume*pb**p.epsilon/demand
    other = (1.-demand)*(w/p.a0)**(-p.epsilon)*output
    hours = q/p.al+labour_b+other/p.a0
    index = (1.-demand)*(w/p.a0)**(1.-p.epsilon)+demand*pb**(1.-p.epsilon)-1.
    labour = w-p.labor_weight*hours**p.labor_elasticity_power*z[:, 7]**p.gamma[0]
    return np.column_stack([index, labour, g['balances'].sum(1)])


def controls(t, x, v):
    """Independent raw, scaled and market tests; no call to allocation or residual."""
    m = t.m
    z = m.positive_anchor*np.exp(v[:, :24])
    q, a = z[:, 0], z[:, 19:22]
    dual = v[:, 26:]*m.c0.spot
    h = target(t, x, z[:, 4])
    tq = m.positive_anchor[0]*np.exp(h[:, 0])
    ta = m.positive_anchor[19:22]*np.exp(h[:, 19:22])
    actual = marginal(m, x, z, q, a, dual)
    goal = marginal(m, x, z, tq, ta, np.zeros_like(dual))
    goods = common.independent(m, x, v)
    # The unchanged material term cancels in the difference. Normalize only
    # after recovering both absolute marginal payments, including ore rents.
    curvature = m.k+m.p.adjustment_q*(1.+m.p.beta)
    qerr = (actual['mc']+actual['credit']+curvature*q)-(goal['mc']+goal['credit']+curvature*tq)
    aerr = actual['entry']-goal['entry']
    basic = static(m, x, z, q, goods)
    slip = v[:, :24]-h
    retained = np.array([1, 2, 5, 6, *range(11, 17), 18, 22, 23])
    transfer = slip[:, 8:11].copy()
    if t.closure == 'shared':
        transfer -= slip[:, 7:8]
    quota = m.positive_anchor[17]*np.exp(v[:, 17])-m.qref
    space = actual['gap']
    unit = m.c0.q*np.r_[m.shares-m.ded*m.mix, m.ded*m.mix]
    err = dict(quantity=peak(qerr), activity=peak(aerr), quantities=peak(actual['bill'], goal['bill']),
               fee=peak(actual['gross']-goods['fee'], actual['net']-goods['margins']['net_fee']),
               equality=peak(basic), allocation=peak(transfer, slip[:, retained], v[:, 24:26]-t.h[:2]),
               inventory=common.comp(quota, slip[:, 17]), capacity=common.comp(space, dual),
               ledger=max(goods['static'].values()))
    normalized = dict(quantity=peak(qerr/m.c0.spot), activity=peak(aerr/m.marginal_scale),
                      equality=peak(basic/np.array([1., m.c0.wage, m.c0.output])),
                      inventory=peak(np.minimum(quota/m.qref, slip[:, 17])),
                      capacity=peak(np.minimum(space/unit, dual/m.c0.spot)))
    raw = T['raw']
    target_clear = (goal['gap'].min(1)>raw)
    target_over = (goal['gap'].min(1)<-raw)
    clear = (space.min(1)>raw) & (abs(dual).max(1)<=raw)
    check = clear | target_clear
    diff = abs(np.column_stack([slip[:, 0], slip[:, 19:22]])).max(1)
    same = float(diff[check].max()) if check.any() else 0.
    counts = dict(nodes=len(x), not_binding=int(clear.sum()), target_clear=int(target_clear.sum()),
                  target_over=int(target_over.sum()), compared=int(check.sum()),
                  changed=int((diff>T['comparison']).sum()),
                  changed_clear=int((check & (diff>T['comparison'])).sum()),
                  rent=int((dual.max(1)>raw).sum()), own=int((dual[:, :3].max(1)>raw).sum()),
                  toll=int((dual[:, 3:].max(1)>raw).sum()),
                  both=int(((dual[:, :3].max(1)>raw) & (dual[:, 3:].max(1)>raw)).sum()),
                  nonpositive=int((actual['net']<=0.).sum()),
                  gross_nonpositive=int((actual['gross']<=0.).sum()))
    bounds = dict(gross_min=float(actual['gross'].min()), net_min=float(actual['net'].min()),
                  floor=goods['floor'], min_relative_output=float((q/tq-1.).min()),
                  max_relative_output=float((q/tq-1.).max()),
                  relative_activity=peak(a/ta-1.), equivalence=same)
    return err, normalized, counts, bounds


def leaf(t, folder, depth):
    errors, scaled, counts, bounds = {}, {}, {}, {}
    n = 8**depth
    with ZipFile(folder/'solution.npz') as file, common.matrix(file, f'x{depth}', (n, 27)) as states, \
         common.matrix(file, f'v{depth}', (n, 32)) as choices, np.errstate(all='raise', under='ignore'):
        for k in range(0, n, 1024):
            size = min(n-k, 1024)
            e, s, count, ranges = controls(t, states(size), choices(size))
            for d, values in ((errors, e), (scaled, s)):
                for key, v in values.items():
                    d[key] = max(d.get(key, 0.), v)
            for key, i in count.items():
                counts[key] = counts.get(key, 0)+i
            for key, val in ranges.items():
                fn = max if key in ('max_relative_output', 'relative_activity', 'equivalence') else min
                bounds[key] = fn(bounds.get(key, val), val)
    require(counts['nodes']==n, 'Terminal population')
    return dict(**counts, **bounds, errors=errors, scaled=scaled, raw=max(errors.values()),
                normalized=max(scaled.values()))


def verify(t, folder):
    """Full #387 cross-check plus all quantity-responsive terminal projections."""
    folder = Path(folder)
    report = read(folder/'audit.json')
    check_hashes(report, src.FILES)
    require(t.mode in ('free', 'near') and t.closure in ('worker', 'shared') and
            list(t.free) == [3, 4, 7] and t.policy.shape==(24, 27), 'Leaf closure')
    result = common.verify(t, folder)
    r = leaf(t, folder, result['depth'])
    margin = result['layers'][-1]
    match = max(abs(margin['gross_fee_min']-r['gross_min']),
                abs(margin['minima']['net_fee']-r['net_min']), abs(margin['positive_floor']-r['floor']))
    fees = (match <= T['comparison'] and r['nonpositive']==margin['failures'].get('net_fee', 0)
            and r['gross_nonpositive']==margin['gross_fee_nonpositive'])
    ok = bool(result['verified'] and r['raw']<=T['raw'] and r['normalized']<=T['normalized']
              and r['equivalence']<=T['comparison'] and not r['changed_clear'] and fees
              and r['floor']>0. and not r['nonpositive'] and not r['gross_nonpositive'])
    result.update(common_verified=result['verified'], verified=ok, agrees=bool(ok==result['reported_passed']),
                  leaf=r, fee_discrepancy=float(match))
    return result



def probe(t, folder, parent):
    """Separately audit the fixed-state diagnostic; never return a tree certificate for it."""
    parent, folder = Path(parent), Path(folder)
    meta = read(folder/'audit.json')
    previous = read(parent/'audit.json')
    check_hashes(meta, src.FILES)
    require(common.digest(parent/'solution.npz') == previous['artifact'] == meta['parent']
            and previous['term']==t.closure and previous['mode']==t.mode
            and previous['depth']==6 and previous['source']==t.artifact
            and meta['artifact'] == common.digest(folder/'leaves.npz'), 'Probe provenance')
    with np.load(folder/'leaves.npz', allow_pickle=False) as f:
        ids, x, original, after = (f[k] for k in ('row', 'x', 'before', 'after'))
    n = meta['count']
    require(len(ids)==2*n and len(set(ids))==2*n and n>0, 'Matched diagnostic group')
    failures, control = [], []
    size = 8**6
    with ZipFile(parent/'solution.npz') as file, common.matrix(file, 'x6', (size, 27)) as states, \
         common.matrix(file, 'v6', (size, 32)) as choices:
        for k in range(0, size, 1024):
            y, w = states(1024), choices(1024)
            take = (ids>=k) & (ids<k+1024)
            pos = ids[take]-k
            require(np.array_equal(x[take], y[pos]) and np.array_equal(original[take], w[pos]),
                    'Unchanged coordinates')
            margins = common.independent(t.m, y, w)['margins']
            invalid = np.minimum.reduce(list(margins.values())) <= 0.
            failures.extend(k+np.flatnonzero(invalid))
            control.extend(k+np.flatnonzero(~invalid)[:max(0, n-len(control))])
    require(len(failures)==n and np.array_equal(ids, failures+control), 'All failed and first good leaves')
    difference = 0.
    for stage, v in [('before', original), ('after', after)]:
        m = t.m
        z = m.positive_anchor*np.exp(v[:, :24])
        dual = v[:, 26:]*m.c0.spot
        a = z[:, 19:22]
        q = z[:, 0]
        independent = marginal(m, x, z, q, a, dual)
        own = a*(m.shares-m.ded*m.mix)/m.slopes
        lam = (own*dual[:, :3]).sum(1)/own.sum(1)
        psi = dual[:, 3:]@m.mix
        margins = common.independent(m, x, v)['margins']
        for group, mask in zip(meta[stage], [slice(0,n), slice(n,2*n)], strict=True):
            failed = {k:int((val[mask]<=0).sum()) for k,val in margins.items() if (val[mask]<=0).any()}
            net = independent['net'][mask]
            require(failed==group['bad'] and int((lam[mask]>T['raw']).sum())==group['multipliers'] and
                    int(((net+lam[mask]-psi[mask])<=0).sum())==group['no_rent'], 'Probe groups')
            metrics = dict(net=net.min(), gross=independent['gross'][mask].min(), q=q[mask].mean(),
                           urgency=independent['credit'][mask].mean(), mean_own=lam[mask].mean(),
                           mean_toll=psi[mask].mean())
            difference = max(difference, *(abs(float(b)-group[k]) for k,b in metrics.items()))
    err, scaled, counts, ranges = controls(t, x, after)
    return dict(verified=bool(max(err.values()) <= T['raw'] and max(scaled.values()) <= T['normalized']
                              and difference <= T['comparison'] and ranges['equivalence'] <= T['comparison']
                              and ranges['floor'] > 0. and not counts['changed_clear']),
                comparison=difference, errors=err, scaled=scaled, **counts, **ranges)
