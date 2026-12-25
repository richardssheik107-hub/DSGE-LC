"""Independent price, contract and cash checks on the full support in section 380."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import live_quota as src, live_floor_verify as stock
from . import live_cap_book as book, live_limit_check as limit
from .record import digest, fingerprints, read, require

FILES = list(dict.fromkeys([*src.FILES, *stock.FILES, *limit.FILES, Path(__file__).resolve()]))
T = src.P['stop']
peak = stock.peak


def pricing(p, z, f):
    """Return normalized values, unnormalized E[M(P'-F)] and SDF weights of I,D,F."""
    n = len(z['forward'])
    c_now = z['consumption'][:, None, 1:]
    c_next = f['consumption'].reshape(n, 16, 4)[:, :, 1:]
    discount = (p.beta/16)*np.exp(np.asarray(p.gamma[1:])*(np.log(c_now)-np.log(c_next)))
    payoff = f['spot'].reshape(n, 16)-z['forward'][:, None]
    wedge = np.einsum('ij,ijk->ik', payoff, discount)
    values = z['forward'][:, None]+wedge/discount.sum(1)
    return values, wedge, discount


def intervals(h, values, quote, size, unit):
    """Maximize each owner's own linear objective on [-size,size] at the submitted F.

    The maximum value L*|q-F| minus the actual h*(q-F) is an independent
    regret check. No near-bound classification enters the numerical gate.
    """
    require(size > 0. and unit > 0. and values.shape == h.shape == (len(quote), 3), 'Interval units')
    premium = values-quote[:, None]
    best = np.clip(h+premium, -size, size)
    regret = size*abs(premium)-h*premium
    # Solve for the price enforcing sum of the three desired positions equal
    # to zero. A common shift in all bids just shifts the price.
    quantities, price = limit.projection(h+premium/unit, size)
    eq = np.column_stack((unit*price, h[:, :2]-quantities[:, :2]))
    return eq, dict(interval=peak(h-best), regret=peak(regret),
                    clearing=peak(h.sum(1)), volume=peak(np.maximum(abs(h)-size, 0.)),
                    projected=peak(h-quantities, unit*price))


def cash(t, x, z):
    """Independent E33 balances from invoices and old contracts. No scarcity transfer."""
    m, p = t.m, t.m.p
    bonds = np.column_stack((x[:, 11:14], -x[:, 11:14].sum(1)))
    inherited = np.column_stack((x[:, 14:16], -x[:, 14:16].sum(1)))
    settlement = (z['spot']-x[:, 16])[:, None]*inherited
    due = (1.-m.late)*z['c']+m.late*x[:, 5]
    advance = m.e*due/p.inventory_survival
    invoice = z['spot']*z['ds']+(1.-m.e)*z['point_price']*x[:, 19]+z['advance_price']*advance
    custody = p.storage_linear*advance
    use = z['cq']+z['cj']+z['extra']+z['adjustment']+z['storage']
    labor = z['q']/p.al+z['nd']+z['y0']/p.a0
    handling = .5*m.K*(z['down']-x[:, 27])**2 if t.extra else 0.
    inflow = np.column_stack((z['w']*labor, invoice-custody-use-z['w']*z['q']/p.al,
                              z['pb']*z['yb']-invoice-z['ac']-handling-z['w']*z['nd'],
                              np.zeros(len(x))))
    inflow[:, 1:] += settlement
    balances = bonds+inflow-z['consumption']-z['bond_price'][:, None]*z['next_bonds']
    goods = z['output']-z['consumption'].sum(1)-use-custody-z['ac']-handling
    collateral = p.collateral_bar*np.exp(x[:, 3])
    room = z['next_bonds'][:, 3]*z['bond_price']-collateral*z['spot']*abs(z['h'][:, 2])
    wealth = bonds[:, 3]+settlement[:, 2]
    errors = dict(budget=peak(balances), resources=peak(goods), settlement=peak(settlement.sum(1)),
                  bond_clear=peak(z['next_bonds'].sum(1)), clearing=peak(z['h'].sum(1)),
                  collateral_rule=peak(z['collateral']-collateral), old_limit=peak(
                      np.maximum(abs(inherited)-t.volume, 0.)))
    return errors, room, wealth, settlement


def controls(t, x, v):
    # Hold position columns in levels. The last six columns are plant duals,
    # not the owners' financial positions.
    n = t.m.npositive
    h = np.column_stack((v[:, n:n+2], -v[:, n:n+2].sum(1)))
    z = t.allocation(x, v)
    d = book.detail(t, x, z)
    other = np.minimum.reduce([a for k, a in d['margins'].items() if k != 'inv'])
    err, room, wealth, payoff = cash(t, x, z)
    err.update(ledger=peak(d['acc']), position_columns=peak(z['h']-h),
               volume=peak(np.maximum(abs(h)-t.volume, 0.)))
    low = dict(collateral=float(room.min()), wealth=float(wealth.min()), strict=float(other.min()))
    return z, err, low, payoff, room


def carry(t, x, z, y, f, wedge, sdf):
    """A binding position limit leaves the stock Euler in actual payoffs.

    The quote substitution must include the signed E[M(P'-F)] wedge.
    """
    m, p = t.m, t.m.p
    a, n = p.inventory_survival, len(x)
    delta, _, _, diagnostics = stock.carry(m, x, z, y, f)
    current = z['spot']-m.share*z['U']+p.storage_linear+p.storage_quadratic*z['inv']
    current += m.kI*(z['inv']-x[:, 18])
    later = (a*(1.-m.share)*f['U']+m.kI*(f['inv']-y[:, 18])).reshape(n, 16)
    price = z['bond_price']*z['forward']
    corrected = current-(later*sdf[:, :, 0]).sum(1)-a*(price+wedge[:, 0])
    errors = dict(e24_wedge=peak(corrected-delta), stock=stock.validity(z['inv'], delta),
                  right_derivative=diagnostics['e19_derivative'], rush=diagnostics['rush'])
    down = None
    if t.extra:
        current = z['spot']+m.K*(z['down']-x[:, 27])-m.kappa*z['pb']*z['yb']/z['down']
        later = m.K*(f['down']-y[:, 27]).reshape(n, 16)
        down = current-(later*sdf[:, :, 1]).sum(1)-price-wedge[:, 1]
        errors['down_wedge'] = peak(down)
    return delta, down, errors


def parent(t, x, z, x1, v1, terminal):
    m = t.m
    n = len(x)
    y = stock.old.transition(m, x, z, t.extra)
    future = y.reshape(-1, m.ns)
    choices = np.repeat(v1, 2, axis=0)
    f, errors, low, pay, margin = controls(t, future, choices)
    delivered = f['spot'].reshape(n, 16)-z['forward'][:, None]
    errors['transfer'] = peak(pay.reshape(n, 16, 3)-z['h'][:, None, :]*delivered[:, :, None])
    errors['transition'] = peak(y-m.successors(x, z), y[:, 1::2]-x1.reshape(n, 8, -1))
    errors['pair'] = peak(*(a[::2]-a[1::2] for k, a in f.items() if k != 'collateral'),
                          np.maximum(0., margin[1::2]-margin[::2]))
    if terminal:
        _, twins = stock.boundary(t, future, choices, f)
        errors.update(twins)
    values, wedge, discount = pricing(m.p, z, f)
    errors['bond_foc'] = peak(discount.sum(1)-z['bond_price'][:, None])
    compressed = {k: a[1::2] for k, a in f.items()}
    errors['valuation'] = peak(values-src.values(m, z, compressed), values-src.values(m, z, f))
    prices, intervals_error = intervals(z['h'], values, z['forward'], t.volume, t.unit)
    for k, e in intervals_error.items():
        errors[k] = max(errors.get(k, 0.), e)
    delta, down, stock_error = carry(t, x, z, future, f, wedge, discount)
    errors.update(stock_error)
    full = {key: w.reshape(n, 16, *w.shape[1:]) for key, w in f.items()}
    normalized, raw = stock.kkt(z['inv'], delta, m.qref, m.pref)
    for scaled, label in ((False, 'raw'), (True, 'scaled')):
        eq = m.conditions(x, z, full, scaled, m.prob).reshape(n, m.nu)
        eq[:, 10:13] = prices/np.array([m.c0.spot, m.c0.q, m.c0.q]) if scaled else prices
        eq[:, 19] = normalized if scaled else raw
        if t.extra:
            eq[:, -1] = down/m.c0.spot if scaled else down
        reported = t.equations(x, z, compressed, scaled)
        errors['fold_'+label] = peak(reported[:, :m.nu]-eq)
        errors[label] = peak(eq, reported)
    return errors, low, np.max(abs(values-z['forward'][:, None]), axis=0), np.max(abs(wedge), axis=0)


def verify(t, directory):
    """Check every archived dynamic parent and its 16 immediate successors. Read only."""
    folder = Path(directory)
    info, f = read(folder/'audit.json'), folder/'solution.npz'
    d = info['depth']
    require(info['sha256_lf'] == fingerprints(src.FILES) and info['policy'] == t.artifact and
            info['position'] == t.position_source and digest(f) == info['artifact'] and
            info['limit'] == t.volume and info['case'] == t.id and info['closure'] == t.closure and
            info['kind'] == t.kind and t.lam == 1., 'Tree, limit, policy or kernel mismatch')
    m = t.m
    require(m.p.shock_persistence[3] >= 0. and m.p.shock_scales[3] > 0. and
            np.array_equal(m.eps, np.asarray(list(product((-1., 1.), repeat=4)))) and
            np.array_equal(m.prob, np.full(16, 1./16)) and
            np.array_equal(t.prob, np.full(8, 1./8)) and peak(t.policy[:, 3]) < 1.e-10,
            'Only collateral twins with valid exposure')
    with np.load(f, allow_pickle=False) as a:
        x, v = ([a[f'{k}{j}'] for j in range(d+1)] for k in ('x', 'v'))
    require(np.array_equal(x[0], t.center[None]), 'Wrong initial conditions')
    maxima, minima, levels = {}, {}, []
    for j in range(d+1):
        require(v[j].shape == (8**j, t.nu) and x[j].shape == (8**j, t.ns), 'Branch count')
        long = np.zeros(3, dtype=int)
        short = np.zeros(3, dtype=int)
        valuation = np.zeros(3)
        wedge = np.zeros(3)
        for start in range(0, len(v[j]), 96 if j < d else 1024):
            end = min(start+(96 if j < d else 1024), len(v[j]))
            state, decision = x[j][start:end], v[j][start:end]
            z, err, low, _, _ = controls(t, state, decision)
            long += (z['h'] >= t.volume-1.e-9).sum(0)
            short += (z['h'] <= -t.volume+1.e-9).sum(0)
            if j == d:
                g, leaf = stock.boundary(t, state, decision, z)
                err.update(leaf, leaf_holdings=peak(z['h']-t.h),
                           leaf_inventory=stock.validity(z['inv'], g))
            else:
                sl = slice(8*start, 8*end)
                more, later, value, pay = parent(t, state, z, x[j+1][sl], v[j+1][sl], j+1 == d)
                valuation = np.maximum(valuation, value)
                wedge = np.maximum(wedge, pay)
                for k, val in more.items():
                    err[k] = max(err.get(k, 0.), val)
                for k, val in later.items():
                    low[k] = min(low[k], val)
            for k, val in err.items():
                maxima[k] = max(maxima.get(k, 0.), val)
            for k, val in low.items():
                minima[k] = min(minima.get(k, np.inf), val)
        require((long+short).tolist() == info['risk'][j]['active'], 'Archived bound counts')
        levels.append(dict(level=j, dynamic=j < d, n=len(x[j]), long=long.tolist(),
                           short=short.tolist(), abs_valuation_gap=valuation.tolist() if j < d else None,
                           abs_sdf_wedge=wedge.tolist() if j < d else None))
    passed = all(e <= (T['settlement'] if k in ('settlement', 'clearing', 'bond_clear', 'transfer')
                       else 1.e-11 if k == 'transition' else T['scaled'] if k == 'scaled' else T['raw'])
                 for k, e in maxima.items())
    return dict(verified=bool(info['passed'] and passed and min(minima.values()) > 0.),
                case=t.id, closure=t.closure, kind=t.kind, depth=d, levels=levels, maxima=maxima,
                min_collateral=minima['collateral'], min_wealth=minima['wealth'],
                min_other=minima['strict'], branches=16*sum(len(u) for u in v[:-1]),
                artifact=info['artifact'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('run', 'local', 'hedges', 'directory'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    r = read(args.directory/'audit.json')
    t = src.Quota(args.run, args.local, 5, r['case'], r['closure'], args.hedges, r['kind'])
    result = verify(t, args.directory)
    print(json.dumps(result, allow_nan=False))
    require(result['verified'], 'Independent quota checks')
