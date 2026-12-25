"""Offline, no re-solve audit of section 379 portfolios and stored first-order policies."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import live_limits as src, live_interest as interest
from .record import digest, fingerprints, read, require

FILES = list(dict.fromkeys([*src.FILES, *interest.FILES, Path(__file__).resolve()]))
TOL = src.P['tolerance']


def peak(*arrays):
    v = [float(np.max(np.abs(x))) for x in arrays]
    require(np.isfinite(v).all(), 'Nonfinite audit')
    return max(v)


def projection(u, limit):
    """Solve sum clip(u_i-price,-L,L)=0 without selecting any candidate face."""
    u = np.asarray(u, dtype=float)
    require(u.ndim == 2 and u.shape[1] == 3 and limit > 0 and np.isfinite(u).all(),
            'Real projections only')
    lo, hi = u.min(1)-limit, u.max(1)+limit
    for _ in range(80):
        price = (lo+hi)*.5
        net = np.clip(u-price[:, None], -limit, limit).sum(1)
        lo = np.where(net > 0, price, lo)
        hi = np.where(net <= 0, price, hi)
    price = (lo+hi)*.5
    return np.clip(u-price[:, None], -limit, limit), price


def portfolio(h, q, limit, price, unit):
    """For a long at +L the holder wants more, for a short at -L less.

    A single step size is unnecessary. Check three positive rescalings of
    individual dollar valuations, with the common price determined by clearing.
    """
    require(h.shape == q.shape == (3,) and min(unit, limit) > 0., 'Holdings and price units')
    weights = np.array([.125, 1., 8.])
    bids = h+weights[:, None]*q/unit
    result, multipliers = projection(bids, limit)
    excess = (q-price)/unit
    buy, sell = np.maximum(excess, 0.), np.maximum(-excess, 0.)
    upper, lower = limit-h, limit+h
    direct = peak(np.minimum(upper, buy), np.minimum(lower, sell),
                  upper*buy, lower*sell, np.minimum(0., limit-abs(h)))
    # Three clearing sector positions imply the one-sided exposure is max |h|.
    net_long = np.maximum(h, 0.).sum()
    net_short = np.maximum(-h, 0.).sum()
    return dict(clearing=peak(h.sum(), net_long-net_short, net_long-abs(h).max()),
                kkt=direct, projected_holdings=peak(result-h),
                projected_price=peak(multipliers/weights-price/unit))


def valuation(spots, consumption, gamma, pbar):
    """Full finite sign support. Exponential tilting checks the quadratic coefficient.

    Each row is a first-order log innovation at unit load, not an observation.
    The common physical mean cancels before the tilt is divided by epsilon^2.
    """
    scores = -np.asarray(gamma)*consumption
    cov = pbar*(scores-scores.mean(0)).T @ (spots-spots.mean())/len(spots)

    def tilt(e):
        sdf = np.expm1(e*scores)
        prices = pbar*np.expm1(e*spots)
        numerator = (sdf-sdf.mean(0)).T @ (prices-prices.mean())/len(prices)
        return numerator/((1.+sdf.mean(0))*e**2)

    half = tilt(1.e-3)
    full = tilt(2.e-3)
    return cov, (4*half-full)/3.


def settings():
    base = src.base
    cost = base.cost.validate(read(base.cost.OUT))['settings']
    fee = base.stats.validate(read(base.stats.OUT))['ranking']
    chosen = {(r['index'], r['scale']): base.b.CASES[r['chosen']][2] for r in fee}
    return {k: v['sigma'] for k, v in cost.items()}, base.demand.scales(), chosen


def model(i, config):
    # The eight prespecified IDs have no extra route shocks. Use the underlying
    # vectorized model for simultaneous differences in every state direction.
    case = src.base.CASES[i]
    require(case[0] == 0, 'Common family')
    m = src.base.model(case, config)
    if case[1] == 'none':
        return m.core
    m.base = m.base.core
    return m


def observables(m, z):
    prod = np.column_stack([z['q_'+r] for r in ('sc', 'mica', 'salt')])
    hours = prod/(z['capacity'][:, None]*m.shares)
    matrix = np.column_stack((prod, prod[:, 1:].sum(1), z['q'], z['spot'], z['forward'], z['inv'],
                              .5*(z['inv']+z['physical']), z['physical'], z['planned'], z['c'],
                              hours, z['raw_buy']))
    if m.ns == 28:
        matrix = np.column_stack((matrix, z['down'], z['use'], z['ds'],
                                  z['use']+z['due'], z['ds']+z['due']))
    return np.log(matrix)


def directions(m, z):
    """Central real perturbations of the entire original system, with both portfolio rows."""
    G, T, h = z['G'], z['T'], z['h']
    center = m.center.copy()
    center[14:16] = h[:2]

    def choice(dx):
        x = center+dx*m.scale
        y = m.positive_anchor*np.exp(dx @ G.T)
        return x, m.recover(x, y, np.broadcast_to(h, (len(x), 3)))

    basis = np.eye(m.ns)
    def block(dx):
        x, a = choice(dx)
        y, b = choice(dx @ T.T)
        future = {k: value[:, None] for k, value in b.items()}
        error = m.conditions(x, a, future, False, np.ones(1)).reshape(len(x), -1)
        outcomes = m.successors(x, a)
        # Antipodal shocks cancel exactly in the conditional state map. The
        # remaining 14 rows are checked separately in the full support test.
        nxt = .5*(outcomes[:, 0]+outcomes[:, -1])
        return np.column_stack((error, (nxt-y)/m.scale, observables(m, a)))

    def difference(step):
        return (block(step*basis)-block(-step*basis))/(2*step)
    numerical = (4*difference(.001)-difference(.002))/3.
    conditions = numerical[:, :m.nu]
    transition = numerical[:, m.nu:m.nu+m.ns]
    output = numerical[:, m.nu+m.ns:].T
    mean = block(np.zeros((1, m.ns)))[:, :m.nu+m.ns]
    _, now = choice(np.zeros((1, m.ns)))
    support = (m.successors(center[None], now)[0]-center)/m.scale
    return dict(center=peak(mean), tangent=peak(conditions), dynamics=peak(transition),
                mapping=peak(output-z['M'][:-1], output[6] @ T-z['M'][-1]),
                future_mean=peak(G[4] @ T-G[5])), support


def check(m, rec, z, ratio):
    n = m.ns
    h, G, T, W = (z[k] for k in ('h', 'G', 'T', 'W'))
    signs = np.asarray(list(product([-1., 1.], repeat=4)))
    require(h.shape == (3,) and G.shape == (m.npositive, n) and T.shape == (n, n) and
            z['M'].shape == ((23 if n == 28 else 18), n) and W.shape == (n, 4) and
            np.array_equal(signs, z['signs']) and np.array_equal(m.prob, np.full(16, 1/16)),
            'Original signs and coefficient dimensions')
    errors, support = directions(m, z)
    loads = signs @ W.T
    expected = np.zeros_like(W)
    expected[:4] = np.diag(np.asarray(m.p.shock_scales)/m.scale[:4])
    errors['support'] = peak(loads-support, W-expected)
    require(errors['support'] < 1.e-10, 'State innovation and analytical branch mismatch')
    log_prices = loads @ G[4]
    consumers = loads @ G[8:11].T
    spot = m.c0.spot
    cov, perturbed = valuation(log_prices, consumers, m.p.gamma[1:], spot)
    price = rec['price_shift']
    limit = m.c0.q*ratio
    unit = float(m.risk_scale**2*spot)
    errors.update(portfolio(h, cov, limit, price, unit))
    errors['perturbation'] = peak(cov-perturbed)/unit
    errors['valuation'] = peak(cov-rec['covariances'], cov-price-rec['surplus'])/unit
    margin = m.p.beta*m.c0.next_bonds[3]-m.p.collateral_bar*spot*abs(h[2])
    errors['records'] = peak(spot**2*log_prices.var()-rec['var'], h-rec['h'], limit-rec['limit'],
                             ratio-rec['ratio'], margin-rec['margin'], .5*abs(h).sum()/m.c0.q-rec['scale'])
    # All old futures positions settle against the same spot innovation.
    errors['settle'] = peak((spot*log_prices[:, None]*h).sum(1))
    roots = abs(np.linalg.eigvals(T))
    neutral = int((abs(roots-1.) < 2.e-7).sum())
    eligible = neutral == 3 and roots.max() <= 1.+2.e-7 and margin > 0.
    face = np.where(abs(h) >= limit-1.e-10, np.sign(h), 0.).astype(int)
    require(face.tolist() == rec['face'], 'Active face label')
    price_keys = ['projected_holdings', 'projected_price', 'kkt', 'perturbation', 'valuation']
    ok = (eligible and max(errors[k] for k in price_keys) < TOL['prices'] and
          max(errors[k] for k in ('clearing', 'settle', 'records')) < TOL['clearing'] and
          max(errors[k] for k in ('center', 'tangent', 'dynamics', 'mapping', 'future_mean')) < TOL['raw'])
    return dict(case=rec['case'], verified=bool(ok), errors=errors, neutral=neutral,
                margin=float(margin), face=face.tolist(),
                face_code=''.join({0: '0', 1: '+', -1: '-'}[u] for u in face))


def verify(folder):
    """Verify the complete designated portfolio set, retaining absent or failed cases."""
    root = Path(folder)
    priors = interest.prior()
    config = settings()
    version = fingerprints(src.FILES)
    require(all(priors[k]['n'] == 5 and priors[k]['missing'] == interest.START[:4]
                for k in ('near', 'strip')), 'Pre-window only')
    cases, failures = [], []
    for i in src.P['ids']:
        m = model(i, config)
        for family, setting in product(src.P['families'], src.P['settings']):
            case = [i, family, setting]
            f = root/str(i)/(family+'_'+setting+'.npz')
            try:
                rec = read(f.with_suffix('.json'))
                require(rec['sha256_lf'] == version and rec['case'] == case and
                        digest(f) == rec['artifact'], 'Source, case or artifact mismatch')
                with np.load(f, allow_pickle=False) as archive:
                    z = dict(archive)
                require(set(z) == {'G', 'T', 'h', 'W', 'M', 'signs'} and
                        all(np.isfinite(a).all() for a in z.values()), 'Coefficient record')
                row = check(m, rec, z, priors[family][setting])
                cases.append(row)
                if not row['verified']:
                    failures.append(dict(case=case, reason='numerical gate'))
            except (ValueError, OSError, KeyError, ArithmeticError, np.linalg.LinAlgError) as exc:
                failures.append(dict(case=case, reason=type(exc).__name__))
    maxima = {k: max(r['errors'][k] for r in cases) for k in cases[0]['errors']} if cases else {}
    counts = dict(Counter(a['face_code'] for a in cases if a['verified']))
    return dict(verified=not failures and len(cases) == len(src.CASES), count=len(src.CASES),
                passed=sum(a['verified'] for a in cases), maxima=maxima, failures=failures,
                faces=counts, cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, required=True)
    print(json.dumps(verify(parser.parse_args().folder), allow_nan=False))
