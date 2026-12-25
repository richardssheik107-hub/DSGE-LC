"""Independent full-chain, scaled-LP and kernel checks for the frozen 362 archives."""
import argparse
import hashlib
from math import log
from pathlib import Path
import warnings

import numpy as np

from .record import (VERIFY, check_hashes, close, digest, fingerprints, read, require,
                     rows, write_json)

OUT = VERIFY/'lc_evidence_live_hull_check_20261225.json'
CASES = {'paired': '重解A/histories/mix/paired',
         'comparison': '扩阶A/histories/mix/fresh',
         'untouched': '配对补全A/mix/histories/mix/untouched'}
KINDS = ('all', 'priced', 'I', 'D', 'F')
MEASURES = ('slope', 'fixed', 'rolling')
LIMITS = dict(primal=1.e-10, dual=1.e-10, mass=2.e-12, band_slack=2.e-12,
              objective=2.e-11, duality_scaled=2.e-9, kernel=2.e-12, hull=2.e-11)
PICKS = (0, 11)


def files(main):
    return list(dict.fromkeys([*main.FILES, main.OUT, main.b.cross.audit.pair.OUT,
                               Path(__file__).resolve()]))


def chain_min(x, y, low, high):
    """Lower convex chain of unique abscissae, clipped to the price interval."""
    unique = {}
    for a, b in zip(x, y, strict=True):
        unique[a] = min(b, unique.get(a, b))
    chain = []
    for u, v in sorted(unique.items()):
        while len(chain) > 1:
            a, b = chain[-2]
            c, d = chain[-1]
            if (v-d)*(c-a) > (d-b)*(u-c):
                break
            chain.pop()
        chain.append((u, v))
    vals = [d for c, d in chain if low <= c <= high]
    for (a, b), (c, d) in zip(chain, chain[1:]):
        left, right = max(low, a), min(high, c)
        if left <= right:
            pick = left if b <= d else right
            vals.append(b+(d-b)*((pick-a)/(c-a)))
    return float(min(vals)) if vals else np.nan


def hull(x, y, price, tol):
    require(len(x) == len(y) > 0 and tol >= 0 and np.isfinite(x).all() and np.isfinite(y).all()
            and np.isfinite(price), 'Invalid hull input')
    lo, hi = price-tol, price+tol
    return chain_min(x, y, lo, hi), -chain_min(x, -np.asarray(y), lo, hi)


def lp(x, y, price, tol):
    """Solve both scaled programs and inspect mass, original price band and dual certificate."""
    from scipy.optimize import OptimizeWarning, linprog
    x, y = np.asarray(x, float), np.asarray(y, float)
    require(x.ndim == 1 and x.shape == y.shape and tol >= 0 and np.isfinite(x).all() and
            np.isfinite(y).all() and np.isfinite(price), 'LP data')
    size = len(x)
    dx = max(np.max(np.abs(x-price)), tol, 1.e-15)
    dy = max(np.ptp(y), 1.e-15)
    A = np.stack([(x-price)/dx, (price-x)/dx])
    cap = np.full(2, tol/dx)
    target = (y-y.min())/dy
    result, gap = [], []
    for c in [target, -target]:
        with warnings.catch_warnings():
            # scipy forwards this HiGHS option even in versions without a scipy-specific wrapper.
            warnings.filterwarnings('ignore', message="Unrecognized options detected: .*threads.*",
                                    category=OptimizeWarning)
            res = linprog(c, A_ub=A, b_ub=cap, A_eq=np.ones((1, size)), b_eq=[1.],
                          method='highs-ds', options={'threads': 1,
                          'primal_feasibility_tolerance': LIMITS['primal'],
                          'dual_feasibility_tolerance': LIMITS['dual']})
        if res.status == 2:
            require(x.min() > price+tol or x.max() < price-tol, 'Unexpected infeasible LP')
            result.append(np.nan)
            continue
        require(res.success and np.isfinite(res.x).all(), 'LP did not converge')
        w = res.x
        dual, shift = res.ineqlin.marginals, res.eqlin.marginals[0]
        require(abs(w.sum()-1) <= LIMITS['mass'] and w.min() >= -LIMITS['primal'] and
                abs(w@x-price) <= tol+LIMITS['band_slack'], 'Bad LP witness')
        error = max(abs(w@c - cap@dual - shift), float(dual.max()), float((A.T@dual+shift-c).max()))
        require(error <= LIMITS['duality_scaled'], 'LP optimality certificate')
        result.append(float(w@y))
        gap.append(float(error))
    return tuple(result), max(gap, default=0.)


def compare(a, b, tol):
    x, y = np.asarray(a), np.asarray(b)
    require(x.shape == y.shape and np.array_equal(np.isnan(x), np.isnan(y)), 'Output shape or empty cells')
    ok = ~np.isnan(x)
    maxerr = float(np.max(abs(x[ok]-y[ok]), initial=0.))
    require(maxerr <= tol, 'Mismatch %.4g exceeds %.4g' % (maxerr, tol))
    return maxerr


def kernel(parent, child, beta, gamma, prob):
    """Rebuild unnormalized beta pi MU'/MU including all four owners. F has no active wedge here."""
    c0, c1 = parent['consumption'], child['consumption']
    require(min(c0.min(), c1.min()) > 0 and np.array_equal(gamma, child['gamma'])
            and np.array_equal(prob, np.ones(16)/16), 'Frozen utility and probabilities')
    weight = np.exp(np.log(prob)[None, None, :, None]+log(beta)
                    -gamma*(np.log(c1)-np.log(c0[:, :, None, :])))
    mu = weight.sum(axis=2)
    kernel = weight/mu[:, :, None, :]
    require(np.max(abs(kernel.sum(2)-1)) <= LIMITS['mass'] and kernel.min() > 0., 'Kernel simplex')
    p, f, price = child['spot'], child['forward'], parent['forward']
    payoff = p - price[..., None]
    raw = np.einsum('tijh,tij->tih', weight, payoff)
    implied = np.einsum('tijh,tij->tih', kernel, p)
    shadow = np.einsum('tijh,tij->tih', kernel[..., 1:], f)
    e = abs(implied[..., 1:]-price[..., None])
    labels = list(child['labels'])
    def obs(name):
        return child['parent_raw'][..., labels.index(name)]
    checks = {'E22.'+agent: compare(raw[..., h], obs('E22.futures_'+agent), LIMITS['kernel'])
              for h, agent in enumerate(('I', 'D', 'F_subgradient'), 1)}
    for h in range(4):
        key = f'E35.bond_euler_WID[{h}]' if h < 3 else 'E35.bond_euler_F'
        checks[key] = compare(parent['bond_price']-mu[..., h], obs(key), LIMITS['kernel'])
    checks['E27'] = compare(implied[..., 3]-price, obs('E27.premium_decomposition_redundant_audit'),
                            LIMITS['kernel'])
    checks['forecast'] = compare(p@prob, parent['forecast'], LIMITS['kernel'])
    checks['premium'] = compare(p@prob-price, parent['premium'], LIMITS['kernel'])
    checks['basis'] = compare(price-parent['spot'], parent['basis'], LIMITS['kernel'])
    checks['E26'] = compare(parent['h'].sum(-1), obs('E26.futures_market'), LIMITS['kernel'])
    checks['normalized'] = compare(raw/mu, implied-price[..., None], LIMITS['kernel'])
    return shadow, e, max(checks.values()), raw[..., 1:]


def extremal(p, f, price, shadow, tolerance):
    least, high = f.min(-1), f.max(-1)
    band = np.empty((*price.shape, 2))
    max_gap, max_lp = 0., 0.
    for i, j in np.ndindex(price.shape):
        point = p[i, j], f[i, j], price[i, j], tolerance
        band[i, j] = hull(*point)
        if i in PICKS:
            endpoints, gap = lp(*point)
            max_gap = max(max_gap, gap)
            max_lp = max(max_lp, compare(band[i, j], endpoints, LIMITS['objective']))
    bottom = np.concatenate((least[..., None], band[..., :1], shadow), -1)
    top = np.concatenate((high[..., None], band[..., 1:], shadow), -1)
    u = np.log(least)[..., None]
    v = np.log(high)[..., None]
    current = np.log(price)[..., None]
    slope = np.stack([np.log(bottom)-current, np.log(top)-current], -1)
    fixed = np.stack([u-np.log(top), v-np.log(bottom)], -1)
    rolling = np.broadcast_to(np.stack([u-current, v-current], -1), fixed.shape)
    result = np.stack([slope, fixed, rolling], -2)
    return result, np.isnan(band[..., 0]), max_gap, max_lp


def archive(main, run, case):
    b = main.b
    directory = run/CASES[case]
    if case == 'paired':
        record, = [r for r in read(b.cross.audit.pair.OUT)['paths'] if r['label'] == 'mix']
    else:
        record, = [r for r in read(b.cross.OUT)['rows'] if r['draw'] == case and r['variant'] == 'mix']
    receipt = directory/'audit.json'
    require(digest(receipt) == record['archive'], 'Historic mix archive')
    saved = read(receipt)
    require(all(saved['meta'][key] == record[key] for key in ('policy', 'correction')), 'Historic policy')
    n, length, seed = b.PLAN['versions'][case]
    order = np.c_[np.arange(n), np.random.default_rng(seed).integers(n, size=(n, length-1))].T
    parent = {}
    for idx, block in enumerate(saved['blocks']):
        start = idx*12
        path = directory/f't{start}.npz'
        require(block['time'] == start and block['sha'] == digest(path), 'Historic block')
        with np.load(path, allow_pickle=False) as data:
            rows_in = dict(data)
        require(np.array_equal(order[start:start+12], rows_in['sign']), 'Historical innovations')
        parent[start] = rows_in
    require(len(parent)*12 == length, 'Historic horizon')
    return parent, b.provenance(record, case)


def snap(folder, subset, main):
    """A running job may have a binary block without its receipt. Ignore only in partial mode."""
    starts = {}
    for case, (_, length, _) in main.b.PLAN['versions'].items():
        expected = list(range(0, length, 12))
        selected = [i for i in expected if (folder/case/f't{i}.json').exists()]
        require(subset or selected == expected, 'Incomplete branch archive '+case)
        starts[case] = selected
    require(any(starts.values()), 'No signed blocks')
    return starts


def histories(parent, block, start, next_block, tol):
    require(np.array_equal(parent['labels'], block['labels']) and len(set(block['labels'])) == 560,
            'Residual order')
    errors = [compare(block['parent_raw'], parent['raw'], tol)]
    ix = np.arange(16)
    count = 12 if next_block is not None else 11
    for i in range(count):
        table, at = (parent, i+1) if i < 11 else (next_block, 0)
        signs = table['sign'][at].astype(int)
        for key in ('spot', 'forward', 'q', 'consumption', 'physical', 'client', 'inv', 'h',
                    'bond_price', 'state', 'raw', 'peak', 'floor', 'settlement'):
            errors.append(compare(block[key][i, ix, signs], table[key][at], tol))
        require(np.array_equal(block['passed'][i, ix, signs], table['passed'][at]),
                f'Gate mismatch after {start+i}')
    return count*16, max(errors)


def ranges(a):
    values = {}
    for i, agent in enumerate(KINDS):
        v = {}
        for j, name in enumerate(MEASURES):
            view = a[..., i, j, :]
            if np.isnan(view).any():
                require(agent == 'priced' and name != 'rolling', 'Invalid empty cells')
                v[name] = [None, None]
            else:
                v[name] = [float(view[..., 0].min()), float(view[..., 1].max())]
        values[agent] = v
    return values


def compare_limits(actual, expected):
    for k, v in actual.items():
        for name, pair in v.items():
            target = expected[k][name]
            if pair[0] is None or target[0] is None:
                require(target == pair, 'Missing envelope')
            else:
                compare(pair, target, LIMITS['hull'])


def history_prices(directory, main, limits):
    """Reprice the unchanged delivery contract and rebuild all 1,500 historical comparisons."""
    cert = read(main.market.OUT)['local_sha256']
    contracts = rows(directory/'strip.csv', cert['strip.csv'])
    data = rows(directory/'matched.csv', cert['matched.csv'])
    matched = {(int(r['rank']), r['quote'], r['origin']): r for r in data}
    require(len(matched) == len(data) == 600, 'Historic link count')
    reference = main.compare_quotes(directory, limits)
    lookup = {(r['rank'], r['quote'], r['n'], r['real'], r['key'], r['method']): r for r in reference}
    require(len(lookup) == len(reference) == 1500, 'Price comparison inventory')
    count = 0
    for rank in range(1, 11):
        tape = [r for r in contracts if int(r['rank']) == rank]
        require(len(tape) == 31, 'Quote length')
        for quote in ('close', 'settle'):
            seq = []
            for a, b in zip(tape, tape[1:]):
                link = matched[rank, quote, a['month']]
                require(link['contract'] == b['code1'] == a['code2'] and
                        (link['day'], link['next_day'], link['month']) == (a['day'], b['day'], b['month']),
                        'Wrong matched contract')
                y, x, z = [log(float(r[k])) for r, k in [(a, quote+'1'), (a, quote+'2'), (b, quote+'1')]]
                compare([x-y, z-x, z-y], list(map(float, (link[k] for k in ('slope', 'fixed', 'rolling')))),
                        LIMITS['kernel'])
                inflation = np.nan
                if b['cpi']:
                    inflation = log(float(b['cpi']))-log(float(a['cpi']))
                    close(z-x-inflation, float(link['real']), LIMITS['kernel'])
                else:
                    require(not link['real'], 'Absent CPI must not be replaced')
                seq.append((x-y, z-x, z-y, inflation))
            for n, real in [(21, True), (25, True), (21, False), (25, False), (30, False)]:
                obs = np.array(seq[:n])
                if real:
                    obs[:, 1:3] -= obs[:, 3:4]
                require(np.isfinite(obs[:, :3]).all(), 'Historic term comparison')
                for j, key in enumerate(MEASURES):
                    vals = obs[:, j]
                    for kind in KINDS:
                        r = lookup[rank, quote, n, real, key, kind]
                        lo, hi = limits[kind][key]
                        if lo is None:
                            require(r['below'] is None and r['above'] is None and r['gap'] is None, 'Missing case')
                        else:
                            require(sum(y < lo for y in vals) == r['below'] and
                                    sum(y > hi for y in vals) == r['above'], 'Range exception count')
                            # With an unrestricted level shift, center residual extremes on [lo, hi].
                            shift = .5*((vals.max()-hi)+(vals.min()-lo))
                            gap = max(0., (vals-shift).max()-hi, lo-(vals-shift).min())
                            close(gap, r['gap'], LIMITS['hull'])
                        count += 1
    return count


def check_case(main, run, folder, case, blocks, model, info):
    parent, meta = archive(main, run, case)
    guard = main.b.TOL
    require(info['policy'] == meta['policy'] and info['correction'] == meta['projection'], 'Frozen rule')
    blocks_hash, values = hashlib.sha256(), []
    peaks = {k: 0. for k in ['kernel', 'lp', 'dual', 'hull', 'normalization', 'history']}
    totals = {k: 0 for k in ['matches', 'failures', 'empty', 'unpaid', 'raw_foc_over', 'disagree']}
    error_max = np.zeros(3)
    for start in blocks:
        row = main.b.verified(folder/case, start, meta)
        blocks_hash.update(f"{case} {start} {row['sha256']}\n".encode())
        with np.load(folder/case/f't{start}.npz', allow_pickle=False) as file:
            archive_data = dict(file)
        base = parent[start]
        count, hist = histories(base, archive_data, start, parent.get(start+12), guard['match'])
        totals['matches'] += count
        z = archive_data
        require(z['raw'].shape == (12, 16, 16, 560) and np.isfinite(z['raw']).all(), 'Branch validity')
        peak = np.max(abs(z['raw']), axis=-1)
        valid = (peak <= guard['raw']) & (z['floor'] > 0) & (z['settlement'] <= guard['settlement'])
        require(np.array_equal(peak, z['peak']) and np.array_equal(valid, z['passed']) and
                row['bad'] == int((~valid).sum()) and row['replay'] <= guard['match'], 'Gates')
        shadow, e, err, raw = kernel(base, z, model.p.beta, np.array(model.p.gamma), model.prob)
        p, f, price = z['spot'], z['forward'], base['forward']
        val, bad, dual, obj = extremal(p, f, price, shadow, guard['raw'])
        target, discrepancy, spread, missing = main.envelope(p, f, z['consumption'], z['gamma'], price)
        err_hull = compare(val, target, LIMITS['hull'])
        err_norm = compare(e, discrepancy, LIMITS['kernel'])
        compare(spread, np.max(shadow, -1)-np.min(shadow, -1), LIMITS['kernel'])
        require(np.array_equal(missing, bad) and np.array_equal(e > guard['raw'], discrepancy > guard['raw']),
                'Kernel classification')
        for key, number in zip(peaks, (err, obj, dual, err_hull, err_norm, hist), strict=True):
            peaks[key] = max(peaks[key], number)
        outside = e > guard['raw']
        raw_over = abs(raw) > guard['raw']
        totals['failures'] += int((~valid).sum())
        totals['empty'] += int(bad.sum())
        totals['unpaid'] += int(outside.sum())
        totals['raw_foc_over'] += int(raw_over.sum())
        totals['disagree'] += int((outside != raw_over).sum())
        error_max = np.maximum(error_max, e.max((0, 1)))
        values.append(val)
    report = dict(case=case, blocks=len(blocks), block_hash=blocks_hash.hexdigest(),
                  maxima=peaks, totals=totals, kernel_errors=error_max.tolist())
    return report, np.concatenate(values)


def run_all(run, folder, quotes, partial):
    from . import live_bounds as main
    require(tuple(main.METHODS) == KINDS and tuple(main.NAMES) == MEASURES
            and main.b.TOL['raw'] == 1.e-8, 'Contract conventions')
    selected = snap(folder, partial, main)
    result = None if partial else main.validate(read(main.OUT))
    model, _, info = main.b.ep.frozen(run/'重解A', 'mix')
    require(np.array_equal(model.prob, np.ones(16)/16) and np.all(abs(model.eps) == 1)
            and len(np.unique(model.eps, axis=0)) == 16, 'Frozen support')
    reports, arrays = [], []
    for case, blocks in selected.items():
        if not blocks:
            continue
        report, values = check_case(main, run, folder, case, blocks, model, info)
        if result is not None:
            original, = [r for r in result['cases'] if r['case'] == case]
            totals = report['totals']
            require([totals[k] for k in ('unpaid', 'empty', 'failures')] ==
                    [original[k] for k in ('unpaid', 'empty', 'failed')], 'Main gate differences')
            compare_limits(ranges(values), original['ranges'])
            compare(report['kernel_errors'], original['kernel_error'], LIMITS['kernel'])
        print(case, len(blocks), report['totals'], report['maxima'], flush=True)
        reports.append(report)
        arrays.append(values)
    limits = ranges(np.concatenate(arrays))
    if result is not None:
        compare_limits(limits, result['combined'])
    comparisons = history_prices(quotes, main, limits)
    total = sum(len(a) for a in selected.values())
    return dict(sha256_lf={} if partial else fingerprints(files(main)), partial=partial, cases=reports,
                blocks=total, checks=LIMITS, states=total*12*16, conditionals=total*12*16*3,
                lp_states=total*16*len(PICKS), lp_problems=total*16*len(PICKS)*2, matched=600,
                comparisons=comparisons, lp_time_indices=list(PICKS))


def verify(r):
    from . import live_bounds as main
    check_hashes(r, files(main))
    require(not r['partial'] and r['checks'] == LIMITS and r['blocks'] == 50 and
            r['states'] == 9600 and r['conditionals'] == 28800 and r['lp_states'] == 1600 and
            r['lp_problems'] == 3200 and r['matched'] == 600 and r['comparisons'] == 1500 and
            r['lp_time_indices'] == [0, 11], 'Incomplete review')
    require([v['case'] for v in r['cases']] == list(CASES), 'Study coverage')
    for v in r['cases']:
        n, t, _ = main.b.PLAN['versions'][v['case']]
        require(v['blocks'] == t//12 and v['totals']['matches'] == n*(t-1), 'Missing transitions')
        for key, limit in zip(('kernel', 'lp', 'dual', 'hull', 'normalization', 'history'),
                              ('kernel', 'objective', 'duality_scaled', 'hull', 'kernel', None), strict=True):
            require(0 <= v['maxima'][key] <= (main.b.TOL['match'] if limit is None else LIMITS[limit]),
                    'Numeric assertion')
    return True


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('run', 'folder', 'quotes'):
        p.add_argument('--'+name, type=Path, required=True)
    action = p.add_mutually_exclusive_group()
    action.add_argument('--partial', action='store_true', help='Check current signed blocks without writing')
    action.add_argument('--public', action='store_true', help='Only after main certification, write once')
    args = p.parse_args()
    report = run_all(args.run, args.folder, args.quotes, args.partial)
    if not args.partial:
        verify(report)
        if args.public:
            write_json(OUT, report)
        else:
            require(report == read(OUT), 'Review differs')
    print('partial' if args.partial else 'complete', report['states'], report['lp_problems'], report['comparisons'])
