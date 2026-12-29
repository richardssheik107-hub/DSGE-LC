"""Audit effective hours on an already installed, authenticated #875 BOTH tree.

No solves and no data paths. Perturbed allocations use fixed controls and
inherited states. Neither new prices nor a counterfactual equilibrium.
"""
from pathlib import Path

import numpy as np
from scripts.lc_evidence import dispatch_hours as test
from scripts.lc_evidence.record import require

FILES = [Path(__file__).resolve()]
ROUTES = ('sc', 'mica', 'salt')
TOL = 1.e-10


def _peak(x):
    return float(np.max(np.abs(x)))


def _add(err, label, *values, tol=TOL):
    a = max(_peak(x) for x in values)
    require(np.isfinite(a) and a <= tol, f'{label} error {a!r}')
    err[label] = max(err.get(label, 0.), a)


def exposure_check():
    """Use distinct notices so a transposed or re-drawn child will fail."""
    err = {}
    d = np.arange(8)/100.
    for p in (0., .5, 1.):
        cal = test.exposure(d, p)
        for j in range(5):
            for route in range(3):
                target = np.ones((8**j, 3))
                if 1 <= j <= 3:
                    for i in range(8**j):
                        target[i, route] -= d[i//(8**(j-1))]*p**(j-1)
                _add(err, 'exposure', test.at(cal, j, route)-target)
    return err


def _book(m, x, v, h):
    """Rebuild controls, processing cells and all funding flows directly."""
    p = m.p
    levels = m.positive_anchor*np.exp(v[:, :24])
    Q, J, C, wage, P, F, bond = levels[:, :7].T
    a = levels[:, 19:22]
    K = x[:, 6]+x[:, 9:11]@p.ramp_weights
    u = v[:, 26:32]*m.c0.spot
    lam, psi = u[:, :3], u[:, 3:]
    raw = m.kR*np.log(levels[:, 22:24])
    price = np.column_stack((raw, np.zeros(len(x))))
    L, old = x[:, 19], x[:, 5]
    older = (L-(1-m.late)*old)/m.late
    fresh = (1-m.e)*L
    reserve = m.e*((1-m.late)*C+m.late*old)/m.loss
    T = m.tau*(fresh+reserve)
    delivered = T[:, None]*m.mix
    stored = levels[:, 17]-m.qref
    flex = Q+m.loss*x[:, 18]-stored-reserve-fresh
    rush = np.maximum(0., m.share*(flex+fresh)-m.loss*x[:, 18])
    U = m.u*rush
    ded = m.tau*m.c0.commitment*(1-m.e+m.e/m.loss)/m.c0.q
    shares_t = ded*m.mix
    shares_o = m.shares-shares_t
    caps, caps_t = a*shares_o, a*shares_t
    feed0 = m.c0.q*shares_o[:2]
    material = p.m_bar*np.exp(x[:, 1])
    r0 = m.c0.q/m.A
    mu = p.alpha_q*r0**m.b
    st = mu*m.b/r0
    slope = m.slopes
    c = material[:, None]+mu-slope*r0
    # No D quantities or common price increments are used to dispatch.
    W = h*caps/slope
    pre = (Q-T+np.sum(W*c, 1))/W.sum(1)
    mc = (Q-T+np.sum(W*(c+price+lam), 1))/W.sum(1)
    own = W*(mc[:, None]-c-price-lam)
    base = W*(pre[:, None]-c)

    def cell(y, cap, b):
        r = y/(h*cap)
        def phi(q):
            return mu*r0/(1+m.b)+mu*(q-r0)+.5*b*(q-r0)**2
        marginal = mu+b*(r-r0)
        bill = cap*(phi(0.)+h*(phi(r)-phi(0.)))+material[:, None]*y
        fixed = (bill-y*(marginal+material[:, None]))/cap
        return bill, fixed, marginal+material[:, None]

    ob, oe, om = cell(own, caps, slope)
    tb, te, tm = cell(delivered, caps_t, st)
    gap = np.column_stack((m.usable*h*caps-own, m.usable*h*caps_t-delivered))
    seg = (tm+psi)@m.mix-mc
    charge = seg+m.xi*(T-m.theta*Q)
    point = P+m.tau*charge
    advance = point-m.share*U+p.storage_linear
    buy = 1.+raw/m.kR
    use = own[:, :2]/feed0
    end = x[:, 25:27]+buy-use
    ore = .5*(m.kR*(buy-1.)**2+m.kB*end**2)@feed0
    op = m.cscale*K[:, None]*(a/K[:, None])**m.eta/m.eta
    adj = .5*m.chi*(a-x[:, 20:23])**2/K[:, None]
    changes = m.chi*(a-x[:, 20:23])/K[:, None]
    entry = (shares_o*(oe-m.usable*h*lam)+shares_t*(te-m.usable*h*psi))/m.shares
    entry += m.eta*op/a+changes
    line = (ob+tb).sum(1)+(op+adj)@m.shares+ore-material*Q
    cq = (ob+tb).sum(1)+(op+adj)@m.shares+ore+.5*p.adjustment_q*(Q-x[:, 4])**2
    ref_mc = p.alpha_q*(Q/a[:, 0])**m.b
    ref_bill = Q*ref_mc/(1+m.b)+op[:, 0]+adj[:, 0]
    fields = dict(hours=h, raw_buy=buy, raw_rho=raw, raw_use=use, raw_end=end, raw_cost=ore,
                  raw_raise=mc-pre, raw_dispatch=(ob-cell(base, caps, slope)[0]).sum(1),
                  raw_rate=own/caps, space=gap, mult=u, activation=entry[:, 0], toll=T,
                  delta_MC=mc-material-p.alpha_q*(Q/K)**p.nu_q, dispatch_mc=mc-material-ref_mc,
                  cq=cq, line_expense=line, dispatch_cost=line-ref_bill, seg_fee=seg,
                  charge=charge, fee=P-.5*material+charge, point_price=point,
                  advance_price=advance, U=U, ds=flex, inv=stored)
    for i, k in enumerate(ROUTES):
        fields['q_'+k] = own[:, i]+delivered[:, i]
        fields['entry_'+k] = entry[:, i]
        fields['feed_'+k] = m.usable*h[:, i]*a[:, i]*m.shares[i]
        fields['toll_'+k] = delivered[:, i]
    # Reconstruct factor demands and transfer without the submitted charge.
    picked = L-m.pickup_r*old+m.loss*m.pickup_r*older
    excess = np.maximum(flex-m.c0.flexible, 0.)
    revenue = (P+m.flex_k*excess)*flex/p.alpha_s
    labor = p.labor_share*revenue/wage
    yb = p.ab*p.fixed_factor**p.phi*labor**p.labor_share*flex**p.alpha_s*picked**p.alpha_c
    pb = revenue/yb
    omega = p.omega_bar/(p.omega_bar+(1-p.omega_bar)*np.exp(-x[:, 0]))
    output = yb*pb**p.epsilon/omega
    y0 = (1-omega)*(wage/p.a0)**(-p.epsilon)*output
    nw = labor+y0/p.a0+Q/p.al
    invoice = P*flex+point*fresh+advance*reserve
    dispatch = p.storage_linear*m.pickup_r*old+.5*m.flex_k*excess**2
    ac = .5*p.adjustment_c*(C-old)**2
    cj = J*(p.pj_bar*np.exp(x[:, 2])+.5*p.chi_j*J+p.congestion*x[:, 7:9].sum(1))
    cj += .5*m.change*(J-x[:, 8])**2
    extra = .5*(m.u*rush**2+m.k*(Q-x[:, 17])**2+m.xi*(T-m.theta*Q)**2)
    storage = p.storage_linear*(stored+reserve)+.5*p.storage_quadratic*stored**2
    adjustment = .5*m.factor*m.c0.spot/m.c0.q*(stored-x[:, 18])**2
    cost = cq+cj+extra+storage+adjustment
    cash = x[:, 14:16]*(P-x[:, 16])[:, None]
    flow = np.column_stack((wage*nw, invoice-cost-wage*Q/p.al+cash[:, 0],
                            revenue-wage*labor-invoice-dispatch-ac+cash[:, 1]))
    face = (x[:, 11:14]+flow-levels[:, 7:10])/bond[:, None]
    fields.update(next_bonds=np.column_stack((face,-face.sum(1))), picked=picked, nw=nw,
                  raw_bond_sum=(face.sum(1)+(-x[:, 11:14].sum(1)-cash.sum(1)-levels[:, 10])/bond))
    # At a perturbed control, revenue + basic output is the cash numeraire.
    income = revenue+y0*wage/p.a0
    uses = cost+ac+dispatch+levels[:, 7:11].sum(1)
    extra_checks = dict(material=price, capacity=caps, mc=mc, own=own, entry=entry,
                        W=W, toll=delivered, cap_t=caps_t, tb=st, invoice=invoice,
                        flow=income-uses, total=output-uses, unit=om+price+lam,
                        change=changes, levels=levels)
    return fields, extra_checks

def _dynamic(t, err, x, v, z, future, child, fields, data, later, next_data):
    """Reconstruct all rows that can change and both transition layouts."""
    m, p, n = t.m, t.m.p, len(x)
    y = data['levels']
    yp = next_data['levels'].reshape(n, 8, -1)
    discount = p.beta/8*(y[:, None, 7:11]/yp[:, :, 7:11])**np.asarray(p.gamma)
    I, D = discount[:, :, 1], discount[:, :, 2]
    Q = y[:, 0]
    adjustment = (I*(yp[:, :, 0]-Q[:, None])).sum(1)-Q+x[:, 4]
    qty = (y[:, 4]-y[:, 3]/p.al-data['mc']-m.share*fields['U']+
           m.theta*m.xi*(fields['toll']-m.theta*Q)-m.k*(Q-x[:, 17])+p.adjustment_q*adjustment)
    line = data['entry']-(I[:, :, None]*next_data['change'].reshape(n, 8, 3)).sum(1)
    ore = fields['raw_rho']+m.kB*fields['raw_end']-(
        I[:, :, None]*later['raw_rho'].reshape(n, 8, 2)).sum(1)
    gross = y[:, 6]-D.sum(1)
    slack = fields['next_bonds'][:, 2]-p.debt_floors[2]
    space = fields['space']/(np.r_[m.other, m.ded*m.mix]*m.c0.q)
    cells = np.minimum(v[:, 26:32], space)
    income = ((1+m.loss*m.pickup_r/m.late)*p.alpha_c/p.alpha_s*
              (yp[:, :, 4]+m.flex_k*np.maximum(later['ds'].reshape(n, 8)-m.c0.flexible, 0.))*
              later['ds'].reshape(n, 8)/later['picked'].reshape(n, 8)
              -(1-m.e)*later['point_price'].reshape(n, 8))
    order = z['queue_shadow']+m.e/m.loss*fields['advance_price']-(D*income).sum(1)
    old = t.allocation(x, v)
    for scaled in (False, True):
        # Rows not directly affected retain their old values at fixed x,v.
        expected = t.equations(x, old, child, scaled).copy()
        expected[:, 2] = fields['raw_bond_sum']/(m.c0.output if scaled else 1.)
        expected[:, 3] = qty/(m.c0.spot if scaled else 1.)
        expected[:, 8] = np.where(slack/m.c0.output < gross/p.beta,
                                  slack/(m.c0.output if scaled else 1.),
                                  gross/(p.beta if scaled else 1.))
        expected[:, 20] = order/(m.pref if scaled else 1.)
        expected[:, 21:24] = line/(m.marginal_scale if scaled else 1.)
        expected[:, 24:26] = ore/(m.kR if scaled else 1.)
        expected[:, 26:32] = cells
        actual = t.equations(x, z, future, scaled)
        diff = np.max(np.abs(expected-actual), axis=0)
        _add(err, 'scaled' if scaled else 'raw', diff)
    transition = m.successors(x, old).copy()
    transition[:, :, 11:14] = fields['next_bonds'][:, None, :3]
    transition[:, :, 25:27] = fields['raw_end'][:, None, :]
    _add(err, 'transition16', m.successors(x, z)-transition)
    _add(err, 'transition8', t.move(x, z)-transition[:, 1::2])


def _compare(t, x, v, h, err, identity=False):
    z = test.technology(t.m, t.allocation(x, v), h)
    old = t.allocation(x, v)
    require(set(z) == set(old) | {'hours'}, 'New calendar field alone')
    fields, data = _book(t.m, x, v, h)
    for key, value in z.items():
        if key in fields:
            _add(err, key, value-fields[key])
        else:
            _add(err, 'untouched', value-old[key])
        if identity and key in old:
            _add(err, 'identity', value-old[key])
    _add(err, 'marginals', data['unit']-data['mc'][:, None],
         data['own'].sum(1)+fields['toll']-z['q'])
    _add(err, 'resources', data['flow']-z['bond_price']*z['raw_bond_sum'],
         data['total']-z['bond_price']*z['raw_bond_sum'])
    cash = fields['toll']*(fields['charge']-old['charge'])
    cost = fields['cq']-old['cq']
    correction = np.column_stack((0.*cost, cash-cost, -cash, cost))
    _add(err, 'value_transfer', (z['next_bonds']-old['next_bonds'])*z['bond_price'][:, None]
         -correction, z['next_bonds'].sum(1))
    return z, fields, data


def _derivatives(t, x, v, h, err):
    """Synthetic log-hour direction, holding actual nominal controls fixed."""
    m = t.m
    z, a = _book(m, x, v, h)
    direction = np.array([1., -.25, .375])
    y, W, T = a['own'], a['W'], a['toll']
    caps, F, bt = a['capacity'], a['cap_t'], a['tb']
    lam, psi = np.split(z['mult'], 2, axis=1)
    dm = -(y@direction)/W.sum(1)
    dy = y*direction+W*dm[:, None]
    dc = -dm-(bt*T/(h*F)*direction)@m.mix
    dr = dy/caps
    dentry = (m.other*(.5*m.slopes*y/caps*(direction*y/caps-2*dr)/h-m.usable*h*lam*direction)
              +m.ded*m.mix*(.5*bt*(T/F)**2/h-m.usable*h*psi)*direction)/m.shares
    duse = dy[:, :2]/m.feed0
    draw = -m.kB*(z['raw_end']*dy[:, :2]).sum(1)
    bill = ((a['mc'][:, None]-a['material']-lam)*dy).sum(1)+draw
    bill -= .5*((m.slopes*y*y/caps+bt*T*T/F)/h)@direction
    cash = z['toll']*dc
    face = np.column_stack((0.*bill, cash-bill, -cash, bill))/a['levels'][:, 6, None]
    values = dict(delta_MC=dm, raw_rate=dr, raw_cost=draw, raw_use=duse, raw_end=-duse,
                  cq=bill, next_bonds=face, charge=dc, advance_price=dc*m.tau,
                  space=np.column_stack((m.usable*h*caps*direction-dy,
                                         m.usable*h*F*direction)))
    for j, k in enumerate(ROUTES):
        values['entry_'+k] = dentry[:, j]
        values['q_'+k] = dy[:, j]

    def apply(step):
        dtype = np.result_type(float, step)
        base = t.allocation(x.astype(dtype), v.astype(dtype))
        return test.technology(m, base, h*np.exp(step*direction))
    step = 1.e-5
    c, left, right = apply(1.e-23j), apply(-step), apply(step)
    for k, expected in values.items():
        _add(err, 'complex', c[k].imag/1.e-23-expected)
        _add(err, 'central', (right[k]-left[k])/(2*step)-expected, tol=1.e-8)


def audit(t, X, V):
    """Input: signed original tree in its BOTH context. Does not alter X,V."""
    require(len(X) == len(V) == 5 and t.nu == 32 and t.ns == 27, 'Original D')
    err = exposure_check()
    original = [t.allocation(x, v) for x, v in zip(X, V)]
    report = []
    for loss in (0., .01, .05):
        cal = test.exposure(np.full(8, loss), 1.)
        path = []
        for j, (x, v) in enumerate(zip(X, V)):
            h = test.at(cal, j)
            require(np.all(h[:, 0] == (1.-loss if j in (1, 2, 3) else 1.))
                    and np.all(h[:, 1:] == 1.), 'One common dated spodumene loss')
            path.append(_compare(t, x, v, h, err, identity=not loss or j in (0, 4)))
        for j in range(4):
            z, fields, data = path[j]
            future, later, next_data = path[j+1]
            _dynamic(t, err, X[j], V[j], z, future, original[j+1], fields, data, later, next_data)
            if not loss:
                _add(err, 'identity_move', t.move(X[j], z).reshape(-1, t.ns)-X[j+1])
            report.append(dict(loss=loss, layer=j, count=len(X[j]),
                               gap_min=float(z['space'].min()),
                               mc_change=_peak(z['delta_MC']-original[j]['delta_MC']),
                               cost_change=_peak(z['cq']-original[j]['cq'])))
    # Probe real binding nodes separately, even when found only in the
    # terminal allocation. This never extends the shock into the leaf rule.
    tight = []
    for j, z in enumerate(original):
        mask = (z['mult'] > 1.e-8).any(1)
        tight.append(int(mask.sum()))
        if mask.any():
            x, v = X[j][mask], V[j][mask]
            h = np.ones((len(x), 3))
            for loss in (.01, .05):
                h[:, 0] = 1.-loss
                _compare(t, x, v, h, err)
            _derivatives(t, x, v, h, err)
    # Independently exercise both types of multiplier contributions
    # in the entry gradient with nonzero synthetic own and toll rents.
    x, v = X[1], V[1].copy()
    v[:, 26:32] = np.arange(1., 7.)/100.
    _derivatives(t, x, v, np.tile([.95, 1., 1.], (len(x), 1)), err)
    extra = _synthetic_toll(t, X[1], V[1], err)
    return dict(checks=err, binding_by_layer=tight, fixed_controls=report,
                synthetic_toll=extra)

def _mixed(t, x, v, h, err):
    """Fixed support: perturb continuous states and controls at once.

    This compares the implemented complex Jacobian with real differences
    of the independent level book. It does not differentiate min at a tie.
    """
    dx = np.broadcast_to(.02*np.sin(np.arange(t.ns)+.6), x.shape)
    dv = np.broadcast_to(.04*np.cos(np.arange(t.nu)+.3), v.shape)
    # Avoid an unrelated kink of the expedited receiving bill at zero.
    v = v.copy()
    v[:, 0] += .02
    v[:, 17] -= .005
    step = 1.e-5
    left, _ = _book(t.m, x-step*dx, v-step*dv, h)
    right, _ = _book(t.m, x+step*dx, v+step*dv, h)
    val = test.technology(t.m, t.allocation(x+1.e-23j*dx, v+1.e-23j*dv), h)
    for k in left:
        expected = (right[k]-left[k])/(2*step)
        _add(err, 'mixed', val[k].imag/1.e-23-expected, tol=1.e-8)


def _synthetic_toll(t, x, v, err):
    """Set the dedicated first cell exactly on its quantity bound.

    This constructs a complementarity test, not a dated loss estimate.
    The synthetic loss and multiplier do not enter the historical paths.
    """
    trial = v.copy()
    trial[:, 26:32] = 0.
    trial[:, 29] = .01
    h = np.ones((len(x), 3))
    _, data = _book(t.m, x, trial, h)
    h[:, 0] = data['toll'][:, 0]/(t.m.usable*data['cap_t'][:, 0])
    fields, data = _book(t.m, x, trial, h)
    keep = (h[:, 0] < 1.) & (fields['space'].min(1) >= -TOL) & (data['own'].min(1) > 0.)
    if keep.any():
        args = x[keep], trial[keep], h[keep]
        z = _compare(t, *args, err)[0]
        _add(err, 'toll_boundary', z['space'][:, 3], z['space']*z['mult'])
        _derivatives(t, *args, err)
        _mixed(t, *args, err)
    return int(keep.sum())
