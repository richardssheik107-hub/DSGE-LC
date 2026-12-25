"""#387. Stream original controls; rebuild physical and financial claims without solver calls."""
from contextlib import contextmanager
from hashlib import sha256
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .record import ROOT, read, require

DOC = ROOT/'references/lc_evidence_live_deep_20261225.json'
FILES = [DOC, Path(__file__).resolve()]
T = read(DOC)['gate']
BLOCK = 192
SIGNS = np.array(list(product((-1., 1.), repeat=4)))


def digest(path):
    """Avoid a second in-memory copy of a depth-six archive."""
    h = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def matrix(file, key, shape):
    with file.open(key+'.npy') as f:
        fmt = np.lib.format
        require(fmt.read_magic(f) == (1, 0), 'Archive version')
        dims, fortran, kind = fmt.read_array_header_1_0(f)
        require(kind == np.dtype('<f8') and dims == shape and not fortran, 'Archive schema '+key)
        def take(n):
            z = np.frombuffer(f.read(n*shape[1]*8), dtype=kind).reshape(n, shape[1])
            require(np.isfinite(z).all(), 'Nonfinite '+key)
            return z
        yield take
        require(not f.read(1), 'Trailing bytes or incomplete layer')


def batches(file, depth):
    """One parent group in memory. Each stream is checked to EOF, including its CRC."""
    for j in range(depth):
        n = 8**j
        with (matrix(file, f'x{j}', (n, 27)) as x, matrix(file, f'v{j}', (n, 32)) as v,
              matrix(file, f'x{j+1}', (8*n, 27)) as y, matrix(file, f'v{j+1}', (8*n, 32)) as u):
            for k in range(0, n, BLOCK):
                count = min(BLOCK, n-k)
                yield j, x(count), v(count), y(8*count), u(8*count)


def peak(*arrays):
    a = np.array([np.max(abs(z)) for z in arrays])
    require(np.isfinite(a).all(), 'Nonfinite residual')
    return float(a.max())


def comp(slack, shadow):
    return peak(np.minimum(slack, shadow), slack*shadow)


def position(h):
    return np.column_stack((h[:, :2], -h[:, :2].sum(1)))


def reprice(cons, future, strikes, price, beta, gamma):
    """All four discount kernels, three direct futures gains, and risk-neutralized quotes."""
    n = len(strikes)
    payoff = price.reshape(n, 16)-strikes[:, None]
    sdf = beta*np.exp(np.asarray(gamma)*(np.log(cons[:, None, :])-np.log(future.reshape(n, 16, 4))))
    discount = sdf.mean(1)
    gain = (sdf[:, :, 1:]*payoff[:, :, None]).mean(1)
    value = np.einsum('mij,mi->mj', sdf[:, :, 1:], price.reshape(n, 16))/(16.*discount[:, 1:])
    return sdf, discount, gain, value


def price_errors(quote, h, gain, value, limit=None):
    """Free quotes must coincide. Three equal limits imply the median reservation price."""
    diff = value-quote[:, None]
    if limit is None:
        return dict(price=peak(gain[:, 0], value[:, 1:]-value[:, :1]), owner_gains=peak(gain, diff))
    require(limit > 0., 'Capacity of each position')
    # One long (short) against a positive (negative) premium is optimal only at the cap.
    cost = limit*abs(diff)-h*diff
    changes = np.clip(h+diff, -limit, limit)-h
    return dict(median_quote=peak(np.median(value, axis=1)-quote),
                headroom=peak(np.maximum(0., abs(h)-limit)), regret=peak(cost),
                price=peak(changes, np.minimum(limit-h, np.maximum(diff, 0.)),
                           np.minimum(limit+h, np.maximum(-diff, 0.))))


def independent(m, x, v):
    """Equalize own marginal costs analytically and invoice committed production once."""
    p = m.p
    surv = p.inventory_survival
    y = m.positive_anchor*np.exp(v[:, :24])
    q, j, c, wage, spot, strike, bond = y[:, :7].T
    cons, h = y[:, 7:11], position(v[:, 24:26])
    carried = position(x[:, 14:16])
    settle = carried*(spot-x[:, 16])[:, None]
    # Dated quantities. Old protected goods supply a fraction e of current orders.
    due = x[:, 19]
    nxt = c+m.late*(x[:, 5]-c)
    reserve = m.e*nxt/surv
    fresh = (1.-m.e)*due
    client = m.tau*reserve
    seller = (1.-m.tau)*reserve
    toll = m.tau*fresh+client
    inv = y[:, 17]-m.qref
    prior = surv*x[:, 18]
    sales = q+prior-inv-reserve-fresh
    urgency = m.share*(sales+fresh)-prior
    urgent_price = m.u*np.maximum(urgency, 0.)
    # Material receipts are in months of each route's steady own use.
    a = y[:, 19:22]
    reserved_share = m.mix*m.tau*m.c0.commitment*(1.-m.e+m.e/surv)/m.c0.q
    slots = a*(m.shares-reserved_share)
    toll_slots = a*reserved_share
    rate0 = m.c0.q/m.A
    mu = p.alpha_q*rate0**m.b
    pre, post = v[:, 26:29]*m.c0.spot, v[:, 29:32]*m.c0.spot
    arrival = 1.+v[:, 22:24]
    rent = v[:, 22:24]*m.kR
    wedge = pre.copy()
    wedge[:, :2] += rent
    weights = slots/m.slopes
    intercept = (q-toll-rate0*slots.sum(1)+(weights*wedge).sum(1))/weights.sum(1)
    own_gap = (intercept[:, None]-wedge)/m.slopes
    own = slots*(rate0+own_gap)
    toll_gap = (toll[:, None]*m.mix)/toll_slots-rate0
    volume = toll[:, None]*m.mix
    capacity = np.column_stack([slots*m.usable-own, toll_slots*m.usable-volume])
    dual = np.column_stack([pre, post])
    feed = (m.shares-reserved_share)[:2]*m.c0.q
    end = x[:, 25:27]+arrival-own[:, :2]/feed
    derivative = mu*m.b/rate0
    charge = (toll_gap*derivative+post)@m.mix-intercept+m.xi*(toll-m.theta*q)
    unit = spot+m.tau*charge
    advance = unit-m.share*urgent_price+p.storage_linear
    payment = spot*sales+unit*fresh+advance*reserve
    # Resource bill contains actual operating expenses, no payment of shadow rents.
    material = p.m_bar*np.exp(x[:, 1])
    def expense(base, delta, curvature):
        return base*(mu*rate0/(1.+m.b)+mu*delta+.5*curvature*delta**2)
    process = (expense(slots, own_gap, m.slopes)+expense(toll_slots, toll_gap, derivative)).sum(1)
    productive = x[:, 6]+x[:, 9:11]@p.ramp_weights
    activation = m.cscale*productive[:, None]*(a/productive[:, None])**m.eta/m.eta
    activation += .5*m.chi*(a-x[:, 20:23])**2/productive[:, None]
    ore = .5*(m.kB*end**2+m.kR*(arrival-1.)**2)@feed
    output = material*q+process+activation@m.shares+ore+.5*p.adjustment_q*(q-x[:, 4])**2
    build = j*(p.pj_bar*np.exp(x[:, 2])+p.congestion*x[:, 7:9].sum(1)+.5*p.chi_j*j)
    build += .5*m.change*(j-x[:, 8])**2
    storing = p.storage_linear*inv+.5*p.storage_quadratic*inv**2+.5*m.kI*(inv-x[:, 18])**2
    extra = .5*(m.u*np.maximum(urgency, 0.)**2+m.k*(q-x[:, 17])**2+m.xi*(toll-m.theta*q)**2)
    custody, order = p.storage_linear*reserve, .5*p.adjustment_c*(c-x[:, 5])**2
    # Compute each first-period budget independently. Old positions settle at this spot.
    revenue = spot*sales/p.alpha_s
    nd = p.labor_share*revenue/wage
    product_b = p.ab*p.fixed_factor**p.phi*nd**p.labor_share*sales**p.alpha_s*due**p.alpha_c
    odds = np.exp(x[:, 0])*p.omega_bar/(1.-p.omega_bar)
    share = odds/(1.+odds)
    final = product_b*(revenue/product_b)**p.epsilon/share
    other = final*(1.-share)*(wage/p.a0)**(-p.epsilon)
    cost = output+build+storing+extra
    payroll = wage*(q/p.al+nd+other/p.a0)
    gross = np.column_stack([payroll, payment-custody-cost-wage*q/p.al,
                             revenue-payment-order-wage*nd, np.zeros(len(x))])
    gross[:, 1:] += settle
    wealth = np.column_stack([x[:, 11:14], -x[:, 11:14].sum(1)])
    balances = (wealth+gross-cons)/bond[:, None]
    required = p.collateral_bar*np.exp(x[:, 3])*spot*abs(h[:, 2])
    margin = balances[:, 3]*bond-required
    gap = dict(cells=comp(capacity, dual), bonds=peak(balances.sum(1)),
               resources=peak(final-cost-cons.sum(1)-custody-order),
               order_stock=peak(own.sum(1)+prior-inv-seller-sales-(1.-m.tau)*fresh,
                                toll-client-m.tau*fresh, q+prior+m.e*due-inv-reserve-due-sales),
               settlement=peak(settle.sum(1), h.sum(1)))
    fee = spot-.5*material+charge
    # All strict economic screens except inventory, which may bind. Keep
    # fees before and after the urgency credit separate in the returned audit.
    margins = dict(urgency=urgency, residual=(1.-m.share)*(sales+fresh)-m.tau*fresh,
                   fresh=fresh, early=reserve, client=client, pledged=seller, toll=toll,
                   committed_own=fresh+reserve-toll, unassigned=q-fresh-reserve,
                   net_fee=fee-m.share*urgent_price, net_spot=spot-m.share*urgent_price,
                   planned=y[:, 16], ds=sales, j=j, c=c, collateral=margin)
    for k, key in enumerate(('sc', 'mica', 'salt')):
        margins['own_'+key] = own[:, k]
        margins['toll_'+key] = volume[:, k]
        margins['unused_'+key] = productive-a[:, k]
        margins['material_'+key] = material
        if k < 2:
            margins['arrival_'+key] = arrival[:, k]
            margins['use_'+key] = own[:, k]/feed[k]
            margins['old_feed_'+key] = 1.+x[:, k+25]
            margins['new_feed_'+key] = 1.+end[:, k]
    for k, name in enumerate('WIDF'):
        margins['consumption_'+name] = cons[:, k]
        if k < 3:
            margins['debt_'+name] = balances[:, k]-p.debt_floors[k]
    floor = min(float(value.min()) for value in margins.values())
    require(np.isfinite(floor), 'Nonfinite economic margin')
    return dict(q=q, c=c, spot=spot, strike=strike, bp=bond, h=h, cons=cons, settle=settle,
                inv=inv, reserve=reserve, price=urgent_price, shadow=y[:, 18]-m.pref,
                plan=y[:, 16], next_due=nxt, bookings=unit, advance=advance,
                a=a, raw=end, buy=rent, capital=j, balances=balances, revenue=revenue,
                margin=margin, floor=floor, static=gap, margins=margins, fee=fee,
                tight=(abs(capacity) <= T['raw']))



def transition(m, x, a):
    """Date all 27 state coordinates, including every ± pair of the original shocks."""
    p = m.p
    n = len(x)
    demand_news = (x[:, 0]-x[:, 23])/m.now
    known = p.shock_persistence[0]*x[:, 0]+m.later*demand_news+x[:, 24]
    lag = x[:, :4]*p.shock_persistence
    lag[:, 0] = known
    y = np.empty((n, 16, 27))
    y[:, :, :4] = lag[:, None]+SIGNS[None]*p.shock_scales
    y[:, :, 4:] = np.column_stack([a['q'], a['c'], (1-p.depreciation)*(x[:, 6]+x[:, 10]),
        x[:, 8], a['capital'], x[:, 7], (1-p.depreciation)*x[:, 9], a['balances'][:, :3],
        a['h'][:, :2], a['strike'], a['plan'], a['inv'], a['next_due'], a['a'], known,
        m.end*demand_news, a['raw']])[:, None]
    return y


def dynamic(t, x, a, child_x, child_v):
    """Independent full support. Reconstruct low-collateral nodes by their primitive state."""
    m, p, n = t.m, t.m.p, len(x)
    y = transition(m, x, a)
    err = dict(state=peak(y[:, 1::2]-child_x.reshape(n, 8, 27)))
    # Keep archived coordinates rather than overwriting a failed transition.
    later = np.repeat(child_x, 2, axis=0)
    later[::2, 3] = y[:, ::2, 3].ravel()
    u = np.repeat(child_v, 2, axis=0)
    z = independent(m, later, u)
    for k, v in z['static'].items():
        err[k] = max(a['static'][k], v)
    err['twins'] = peak(z['spot'][1::2]-z['spot'][::2], z['inv'][1::2]-z['inv'][::2],
                        z['cons'][1::2]-z['cons'][::2],
                        np.maximum(0., z['margin'][1::2]-z['margin'][::2]))
    def view(arr):
        return arr.reshape(n, 16, *arr.shape[1:])
    err['payment'] = peak(view(z['settle'])-a['h'][:, None]*(view(z['spot'])-a['strike'][:, None])[:, :, None])
    err['reserve_delivery'] = peak(m.e*view(later[:, 19])-p.inventory_survival*a['reserve'][:, None])
    sdf, discount, gain, price = reprice(a['cons'], z['cons'], a['strike'], z['spot'], p.beta, p.gamma)
    err.update(price_errors(a['strike'], a['h'], gain, price, t.volume if t.mode=='near' else None))
    err['sdf'] = peak(discount-a['bp'][:, None])
    err['exposure'] = peak(gain-(price-a['strike'][:, None])*discount[:, 1:])
    if t.mode == 'near':
        err['inherited_limit'] = peak(np.maximum(abs(position(x[:, 14:16]))-t.volume, 0.),
                                      np.maximum(abs(z['h'])-t.volume, 0.))
    def pv(values, lender):
        w = sdf[:, :, lender]
        return np.einsum('ij,ij...->i...', w, view(values))/16.
    err['planning'] = peak(discount[:, 1]*a['plan']-pv(z['q'], 1))
    err['ore'] = peak(a['buy']+m.kB*a['raw']-pv(z['buy'], 1))
    err['orders'] = peak(p.adjustment_c*(a['c']-x[:, 5])-(1.-m.late)*a['shadow']-
                         pv(m.late*z['shadow']+p.adjustment_c*(z['c']-later[:, 5]), 2))
    err['batches'] = peak(a['shadow']+m.e*a['advance']/p.inventory_survival-
                          pv(p.alpha_c*z['revenue']/later[:, 19]-(1.-m.e)*z['bookings'], 2))
    # Direct producer Euler condition. A constrained futures holder need not
    # assign the quoted futures price to the next-period spot payoff.
    current = a['spot']+p.storage_linear+p.storage_quadratic*a['inv']-m.share*a['price']
    current += m.kI*(a['inv']-x[:, 18])
    relief = p.inventory_survival*(1-m.share)*z['price']+m.kI*(z['inv']-later[:, 18])
    gap = current-pv(p.inventory_survival*z['spot']+relief, 1)
    using_quote = current-pv(relief, 1)-p.inventory_survival*(a['bp']*a['strike']+gain[:, 0])
    err['inventory'] = comp(a['inv'], gap)
    err['carry_wedge'] = peak(gap-using_quote)
    return err, gap, z


def terminal(t, x, v, g):
    """Check the projected inventory, not a fictitious terminal Euler condition."""
    m = t.m
    cash = x.copy()
    cash[:, 12:14] += (x[:, 14:16]-t.h[:2])*(g['spot']-x[:, 16])[:, None]
    pred = ((cash-t.center)/m.scale)@t.policy[[5, 17]].T
    edge = np.log(m.qref/m.positive_anchor[17])
    return dict(leaf_inventory=peak(v[:, 17]-np.maximum(pred[:, 1], edge)),
                leaf_quote=peak(v[:, 5]-pred[:, 0]), leaf_holdings=peak(g['h']-t.h))


def layer(j, d):
    return dict(layer=j, dynamic=j<d, nodes=0, zero=0, strict=0 if j<d else None,
                bad=0, first_bad=None, failures={}, minima={}, zero_and_bad=0,
                gross_fee_min=np.inf, gross_fee_nonpositive=0, bad_except_fee=0, fee_only=0,
                capacity=0, positive_floor=np.inf, min_collateral=np.inf,
                peak_position_over_q=0., minimum_gross_over_q=np.inf, max_error=0.)


def update(r, a, gap, errors):
    i = a['inv']
    bad = np.zeros(len(i), dtype=bool)
    other = bad.copy()
    for key, value in a['margins'].items():
        failed = value <= 0.
        r['minima'][key] = min(r['minima'].get(key, np.inf), float(value.min()))
        count = int(failed.sum())
        if count:
            r['failures'][key] = r['failures'].get(key, 0)+count
            bad |= failed
            if key != 'net_fee':
                other |= failed
    if r['first_bad'] is None and bad.any():
        r['first_bad'] = r['nodes']+int(np.flatnonzero(bad)[0])
    r['bad'] += int(bad.sum())
    r['bad_except_fee'] += int(other.sum())
    r['fee_only'] += int((bad & ~other).sum())
    r['zero_and_bad'] += int((bad & (abs(i) <= T['raw'])).sum())
    r['gross_fee_min'] = min(r['gross_fee_min'], float(a['fee'].min()))
    r['gross_fee_nonpositive'] += int((a['fee'] <= 0.).sum())
    r['nodes'] += len(i)
    r['zero'] += int((abs(i) <= T['raw']).sum())
    if gap is not None:
        r['strict'] += int(((abs(i) <= T['raw']) & (gap > T['raw'])).sum())
    r['capacity'] += int(a['tight'].any(1).sum())
    r['positive_floor'] = min(r['positive_floor'], a['floor'])
    r['min_collateral'] = min(r['min_collateral'], float(a['margin'].min()))
    r['peak_position_over_q'] = max(r['peak_position_over_q'], float((abs(a['h']).max(1)/a['q']).max()))
    r['minimum_gross_over_q'] = min(r['minimum_gross_over_q'], float(((i+a['reserve'])/a['q']).min()))
    r['max_error'] = max(r['max_error'], *errors.values())


def verify(t, folder):
    """Verify depth-3 through depth-6 archives. No solver methods are called."""
    folder = Path(folder)
    f = folder/'solution.npz'
    rec = read(folder/'audit.json')
    d = rec['depth']
    require(d in (3, 4, 5, 6) and t.id == 6 and not t.extra and t.lam == 1. and
            t.mode in ('free', 'near') and t.m.npositive == 24 and t.ns == 27 and t.nu == 32 and
            np.array_equal(t.m.eps, SIGNS) and np.array_equal(t.m.prob, np.ones(16)/16.), 'G6 design')
    require(digest(f) == rec['artifact'] and
            rec.get('policy', rec.get('source')) == t.artifact and
            rec.get('term', rec.get('closure')) == t.closure and
            rec.get('mode', rec.get('kind', 'free')) == t.mode, 'Archive and policy')
    reports = [layer(j, d) for j in range(d+1)]
    errors = {}
    extended_floor = min_room = np.inf
    with ZipFile(f, 'r') as file, np.errstate(all='raise', under='ignore'):
        expected = {f'{k}{j}.npy' for k in 'xv' for j in range(d+1)}
        require(set(file.namelist()) == expected and len(file.namelist()) == len(expected),
                'Archive members')
        for j, x, v, y, child in batches(file, d):
            a = independent(t.m, x, v)
            err, gap, all_children = dynamic(t, x, a, y, child)
            if j == 0:
                err['anchor'] = peak(x-t.center)
            extended_floor = min(extended_floor, a['floor'], all_children['floor'])
            min_room = min(min_room, float(a['margin'].min()), float(all_children['margin'].min()))
            update(reports[j], a, gap, err)
            if j+1 == d:
                leaf = independent(t.m, y, child)
                check = terminal(t, y, child, leaf)
                update(reports[d], leaf, None, {**leaf['static'], **check})
                err.update(check)
            for k, val in err.items():
                errors[k] = max(errors.get(k, 0.), val)
    require([r['nodes'] for r in reports] == [8**j for j in range(d+1)], 'Layer coverage')
    parents = sum(r['nodes'] for r in reports[:-1])
    settlement = max(errors['settlement'], errors['payment'])
    raw = max(errors.values())
    numerical = raw <= T['raw'] and settlement <= T['settlement']
    economic = extended_floor > 0. and min_room > 0. and all(r['bad']==0 for r in reports)
    ok = numerical and economic
    return dict(verified=bool(ok), numerical=bool(numerical), economic=bool(economic),
                reported_passed=bool(rec['passed']), agrees=bool(rec['passed']==ok),
                depth=d, artifact=rec['artifact'], mode=t.mode, term=t.closure,
                nodes=parents+reports[-1]['nodes'], parents=parents, branches=16*parents, raw=raw,
                settlement=settlement, min_collateral=min_room, positive_floor=extended_floor,
                errors=errors, layers=reports)
