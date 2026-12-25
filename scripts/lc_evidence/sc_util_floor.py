"""#307. Certified minimum observed load volatility on the #299 calendar.

Only the dated monthly denominators vary. The optimizer proposes a path;
integer tangent and feasible-point certificates, not a status code, bound
the minimum of the centered quadratic. No model parameters are fitted.
"""
import argparse
from calendar import monthrange
from decimal import Decimal, localcontext
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from . import sc_market as sm
from .record import (ROOT, VERIFY, check_hashes, fingerprints, finish, mapped,
                     months, private_directory, read, require, rows, write_json)


DOC = ROOT/'references/lc_evidence_sc_util_floor_20261225.json'
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*sm.FILES, DOC, Path(__file__).resolve()]))
PLAN = read(DOC)
DATES = months(*PLAN['months'])
DAYS = [monthrange(*map(int, t.split('-')))[1] for t in DATES]
UNITS = 10**PLAN['scale_digits']
GUARD = PLAN['log_guard_ticks']
DESIGN = list(product(PLAN['outputs'], PLAN['bands'], PLAN['constraints']))
PREVIEW = sm.CONFIG[:PLAN['preview_groups']]


def logticks(source, divisor):
    """Inputs are the archived, printed decimals. Decimal.ln is correctly rounded."""
    out = []
    with localcontext() as c:
        c.prec = 60
        for a, b in zip(source, divisor, strict=True):
            x, d = Decimal(str(a)), Decimal(str(b))
            require(0 < x < 10**12 and 1 <= d <= 31 and x >= Decimal('1e-12'), 'Log range')
            out.append(int(((x.ln()-d.ln())*UNITS).to_integral_value()))
    return out


def tighten(lo, hi, ordered):
    if not ordered:
        return lo, hi
    L, H = lo.copy(), hi.copy()
    for i in range(1, len(lo)):
        L[i] = max(L[i], L[i-1])
        H[-i-1] = min(H[-i-1], H[-i])
    return L, H


def linear(coeff, lo, hi, ordered):
    """Exact with integer inputs. Every vertex block touches a box endpoint."""
    if not ordered:
        return sum(a*(l if a >= 0 else h) for a, l, h in zip(coeff, lo, hi, strict=True))
    values = sorted(set(lo+hi))
    dp = [0]*len(values)
    for a, l, h in zip(coeff, lo, hi, strict=True):
        best = None
        for j, z in enumerate(values):
            if dp[j] is not None and (best is None or dp[j] < best):
                best = dp[j]
            dp[j] = best+a*z if best is not None and l <= z <= h else None
    return min(v for v in dp if v is not None)


def project(x, lo, hi, ordered):
    """Euclidean projection onto intervals, pooling adjacent violations when ordered."""
    if not ordered:
        return np.clip(x, lo, hi)
    blocks = []
    for z, a, b in zip(x, lo, hi, strict=True):
        blocks.append((1, z, a, b, min(b, max(a, z))))
        while len(blocks) > 1 and blocks[-2][-1] > blocks[-1][-1]:
            m, y, lower, upper, _ = blocks.pop()
            n, t, l, h, _ = blocks.pop()
            a, b = max(l, lower), min(h, upper)
            require(a <= b, 'Incompatible ordered pool')
            blocks.append((m+n, t+y, a, b, min(b, max(a, (t+y)/(m+n)))))
    return np.array([x for n, _, _, _, x in blocks for _ in range(n)])


def certificate(y, lo, hi, edges, ordered, witness):
    """Integer convex supporting plane; the mean is unrestricted, even after a gap.

    If u=diff(y-x), F=m*sum(u²)-sum(u)² equals m(m-1)*variance (in ticks²).
    Differentiate F in x. The y derivative has opposite sign. Widen x and
    allow every y to move by GUARD ticks before taking the tangent minimum.
    A feasible x in the tightened box gives the other end of the bracket.
    """
    require(all(l+GUARD <= x <= h-GUARD for l, h, x in zip(lo, hi, witness, strict=True))
            and (not ordered or witness == sorted(witness)), 'Feasible point')
    load = [a-x for a, x in zip(y, witness, strict=True)]
    u = [load[j]-load[i] for i, j in edges]
    m, total = len(u), sum(u)
    require(m >= 2, 'At least two differences')
    obj = m*sum(z*z for z in u)-total*total
    gradient = [0]*len(y)
    for z, (i, j) in zip(u, edges, strict=True):
        gradient[i] += 2*(m*z-total)
        gradient[j] -= 2*(m*z-total)
    value = linear(gradient, [l-GUARD for l in lo], [h+GUARD for h in hi], ordered)
    loss = sum(g*w+GUARD*abs(g) for g, w in zip(gradient, witness, strict=True))-value
    require(0 <= loss and obj >= 0, 'Support bound')
    # The rounding error in the SD is <= 2*GUARD*sqrt(m/(m-1)) ticks.
    den = m*(m-1)
    low = math.isqrt(max(0, obj-loss)//den)
    high = math.isqrt(obj//den)+1+3*GUARD
    return dict(lower=max(0., math.nextafter(low/UNITS, -math.inf)),
                upper=math.nextafter(high/UNITS, math.inf), objective=obj, tangent_loss=loss,
                witness=json.dumps(witness, separators=(',', ':')))


def minimize(y, lo, hi, edges, ordered):
    """Return a certified bracket, or a dated incompatibility of two bounds."""
    if ordered:
        clashes = [(i, j) for j in range(len(lo)) for i in range(j) if lo[i]-hi[j] > 2*GUARD]
        if clashes:
            return None, clashes[0]
    L, H = tighten([l+GUARD for l in lo], [h-GUARD for h in hi], ordered)
    require(all(a <= b for a, b in zip(L, H, strict=True)), 'Unresolved endpoint rounding')
    a, b, q = [np.array(t, dtype=float)/UNITS for t in (L, H, y)]
    op = np.zeros((len(edges), len(y)))
    for r, (i, j) in enumerate(edges):
        op[r, i], op[r, j] = -1., 1.
    op -= op.mean(0)
    # ||centered first-difference||_2 <= 2. FISTA on half the squared norm.
    x = v = (a+b)*.5
    for it in range(2001):
        if it % 10 == 0:
            w = [min(h, max(l, round(float(s)*UNITS))) for s, l, h in zip(x, L, H, strict=True)]
            r = certificate(y, lo, hi, edges, ordered, w)
            if r['upper']-r['lower'] <= PLAN['max_sd_gap']:
                return dict(**r, iterations=it), None
        new = project(v-.25*(op.T@(op@(v-q))), a, b, ordered)
        v = new+it/(it+3)*(new-x)
        x = new
    raise ValueError('Uncertified optimum: no relaxation of the gap')


def inputs(base, night, archive):
    """Same 22 levels as #299, including the extra May 2024 starting level."""
    t = sm.t
    require(t.rm.PLAN['months'] == DATES and len(DATES) == 22 and sm.COLS[8] == 'sd_q',
            'Fixed market dates')
    data, _ = t.rm.instruments(base, night/'后期核验A', night/'报价时点E', night/'调查扩展A/月度')
    _, _, _, r, _ = t.rs.os.load(base, night)
    first = mapped(t.rs.os.costs.panel(base), 'month')[DATES[0]]
    raw = np.vstack([[float(first[k+'_t']) for k in ('sc', 'mica', 'salt')], r[:21, :3]])
    require(raw.shape == (22, 3) and raw.min() > 0 and np.array_equal(raw, np.rint(raw)), 'Survey tonnes')
    qty = {'primary': raw.sum(1).astype(int), 'sc': raw[:, 0].astype(int)}
    prices = {}
    for rank in range(1, 15):
        p, twin = [data[f'{rank}_{k}'] for k in ('close', 'settlement')]
        np.testing.assert_array_equal(p[:, 0], twin[:, 0])
        np.testing.assert_allclose(p[:, 1], np.diff(np.log(qty['primary'])), rtol=0., atol=1.e-12)
        prices[rank] = p[:, 0]
    cap = mapped(rows(archive/'monthly.csv', read(t.growth.CAP)['local_sha256']['monthly.csv']), 'month')
    bands = {}
    for route, flag in product(PLAN['outputs'], PLAN['bands']):
        suffix = '' if flag == 'main' else '_wide'
        bands[route, flag] = tuple([cap[t][route+'_'+k+suffix] for t in DATES] for k in ('low', 'high'))
        lo, hi = np.array(bands[route, flag], dtype=float)
        require(((lo > 0.) & (lo < hi)).all(), 'Proper capacity intervals')
    return qty, bands, prices


def price_bounds(p, y, lo, hi, edges, ordered):
    """Sign of sample covariance: denominator-free and common across the sequence."""
    c = np.zeros(len(y))
    for a, (i, j) in zip((p-p.mean())/(len(p)-1), edges, strict=True):
        c[i] -= a
        c[j] += a
    a, b = [list(np.array(u, dtype=float)/UNITS) for u in (lo, hi)]
    fixed = c@(np.array(y, dtype=float)/UNITS)
    guard = PLAN['price_guard']
    return float(fixed+linear(-c, a, b, ordered)-guard), float(fixed-linear(c, a, b, ordered)+guard)


def solve(qty, bands, prices):
    details, quotes = [], []
    for route, band, mode in DESIGN:
        q = qty[route]
        ordered = mode != 'free'
        divisor = DAYS if mode == 'day_nondecreasing' else [1]*len(DATES)
        original = [logticks(src, divisor) for src in (q, *bands[route, band])]
        for omit in ['', *DATES]:
            idx = [j for j, t in enumerate(DATES) if t != omit]
            keep = [j for j in range(len(DATES)-1) if j in idx and j+1 in idx]
            edges = [(idx.index(j), idx.index(j+1)) for j in keep]
            y, lo, hi = [[u[i] for i in idx] for u in original]
            tag = dict(route=route, band=band, constraint=mode, omit=omit)
            raw = [float(np.std(np.diff(np.log(z))[keep], ddof=1)) for z in (q, q/DAYS)]
            proof, conflict = minimize(y, lo, hi, edges, ordered)
            row = dict(**tag, n=len(keep), monthly=raw[0], daily=raw[1], earlier='', later='',
                       lower='', upper='', objective='', tangent_loss='', witness='', iterations='')
            if conflict is not None:
                row['earlier'], row['later'] = [DATES[idx[k]] for k in conflict]
            else:
                row.update(proof)
                for rank, p in prices.items():
                    left, right = price_bounds(p[keep], y, lo, hi, edges, ordered)
                    quotes.append(dict(**tag, rank=rank, low=left, high=right))
            details.append(row)
    return details, quotes


def extrema(rows_):
    if not rows_:
        return None
    return [min(x['lower'] for x in rows_), min(x['upper'] for x in rows_)]


def signs(x):
    pos, neg = sum(v['low'] > 0 for v in x), sum(v['high'] < 0 for v in x)
    return [len(x), pos, neg, len(x)-pos-neg]


def summarize(details, quotes):
    out = {}
    for route, band, mode in DESIGN:
        def pick(r):
            return (r['route'], r['band'], r['constraint']) == (route, band, mode)
        all_rows = [r for r in details if pick(r)]
        require([r['omit'] for r in all_rows] == ['', *DATES], 'Every original omission')
        ok = [r for r in all_rows if r['witness']]
        first = all_rows[0]
        price = [r for r in quotes if pick(r)]
        full = [r for r in price if not r['omit']]
        ten = [r for r in full if r['rank'] == 10]
        require(len(price) == 14*len(ok) and len(ten) == int(bool(first['witness'])), 'Price cases')
        out.setdefault(route, {})[band+'_'+mode] = dict(
            feasible=len(ok), full=extrema([first] if first['witness'] else []), relaxed=extrema(ok),
            conflict=[first['earlier'], first['later']] if first['earlier'] else [],
            omit=min(ok, key=lambda r: r['upper'])['omit'] if ok else None,
            gap=max((r['upper']-r['lower'] for r in ok), default=None),
            tenth=[ten[0]['low'], ten[0]['high']] if ten else None,
            full_signs=signs(full), tenth_signs=signs([r for r in price if r['rank'] == 10]),
            all_signs=signs(price))
    return out


def raw_sd(details):
    out = {}
    for route in PLAN['outputs']:
        kept = [r for r in details if r['route'] == route and r['band'] == 'main'
                and r['constraint'] == 'free']
        out[route] = {k: [r[k] for r in kept] for k in ('monthly', 'daily')}
    return out


def evaluate(sd_q, flags, floors):
    """Compare any vector of simulated load SDs to one output's certified floors.

    A point above a lower bound is never called a joint match. The second and
    third counts distinguish flagged exclusions and unresolved brackets.
    """
    x = np.asarray(sd_q, dtype=float)
    bad = np.asarray(flags)
    require(x.ndim == 1 and x.shape == bad.shape and bad.dtype == bool and len(x) > 0
            and np.isfinite(x).all() and x.min() > 0, 'All model windows')
    def classify(f):
        if f is None:
            return None
        lo, hi = f
        return [int((x < lo).sum()), int(((x < lo) & bad).sum()),
                int(((x >= lo) & (x <= hi)).sum()), float(lo/x.max())]
    return dict(n=len(x), bad=int(bad.sum()), minimum=float(x.min()), median=float(np.median(x)),
                maximum=float(x.max()), bounds={k: [classify(r['full']), classify(r['relaxed'])]
                                              for k, r in floors.items()})


def compare(market, floors, groups=None, raw=None):
    """Read #299 archives once. Return per-policy and pooled comparisons and private rows."""
    groups = sm.CONFIG if groups is None else list(groups)
    require(groups and len(set(groups)) == len(groups) and set(groups) <= set(sm.CONFIG), 'Known policies')
    by = {k: [] for k in PLAN['outputs']}
    cases, table = [], []
    for g, label in groups:
        h, file = sm.verify(market, g, label)
        with np.load(file, allow_pickle=False) as data:
            flags = data['flags']
            require(flags.shape == (352,) and flags.dtype == bool and h['origin'] == 18, 'Fixed histories')
            for route in by:
                if raw is not None:
                    for view, levels in raw[route].items():
                        target = data[route+'_'+view][:, :, 8]
                        np.testing.assert_allclose(target, np.tile(levels, (28, 1)), atol=2.e-12, rtol=0.)
                prefix = route+'_load_'
                value = data[prefix+'0.5'][:, 8]
                for w in ('0', '1'):
                    np.testing.assert_array_equal(value, data[prefix+w][:, 8])
                by[route].append((value, flags))
                key = dict(group=g, label=label, route=route)
                cases.append(dict(**key, source=h['sha'], **evaluate(value, flags, floors[route])))
                table.extend(dict(**key, index=j, failed=bool(flags[j]), sd_q=float(sd))
                             for j, sd in enumerate(value))
    summary = {}
    for route, blocks in by.items():
        x, bad = [np.concatenate(t) for t in zip(*blocks, strict=True)]
        summary[route] = evaluate(x, bad, floors[route])
    return cases, summary, table


def validate(v, preview=False):
    check_hashes(v, FILES if preview else [*FILES, sm.OUT])
    require(v['plan'] == PLAN and v['preview'] is preview, 'Design and publication mode')
    groups = PREVIEW if preview else sm.CONFIG
    keys = [(g, l, k) for g, l in groups for k in PLAN['outputs']]
    require([(a['group'], a['label'], a['route']) for a in v['cases']] == keys, 'Coverage')
    if not preview:
        upstream = sm.validate(read(sm.OUT))
        for row in v['cases']:
            source, = [r for r in upstream['results'] if (r['group'], r['label'], r['view'])
                       == (row['group'], row['label'], row['route']+'_load')]
            require(source['source'] == row['source'] and source['bad'] == row['bad']
                    and abs(source['med'][8]-row['median']) < 1.e-12, 'Same #299 windows')
    for route in PLAN['outputs']:
        raw = v['raw'][route]
        require(list(raw) == ['monthly', 'daily'] and all(len(t) == 3 and 0 < t[1] <= t[0] <= t[2] for t in raw.values()),
                'Output monthly and daily dispersions')
        floors = v['floors'][route]
        require(list(floors) == [k+'_'+m for k, m in product(PLAN['bands'], PLAN['constraints'])],
                'Every sensitivity')
        for key, f in floors.items():
            n = f['feasible']
            require(0 <= n <= 23 and (n == 0) == (f['relaxed'] is None) == (f['gap'] is None)
                    and (f['full'] is None) == bool(f['conflict']) == (f['tenth'] is None)
                    and (not n or (0 <= f['gap'] <= PLAN['max_sd_gap'] and f['omit'] in ['', *DATES]))
                    and (not key.endswith('_free') or n == 23), 'Feasible subsets')
            for k in ('full', 'relaxed'):
                z = f[k]
                if z is not None:
                    require(0 <= z[0] <= z[1] <= z[0]+PLAN['max_sd_gap'] and z[1] >= f['relaxed'][0],
                            'SD bracket')
            for k, count in [('all_signs', n*14), ('tenth_signs', n), ('full_signs', 14*int(f['full'] is not None))]:
                r = f[k]
                require(r[0] == count == sum(r[1:]) and min(r) >= 0, 'Covariance signs')
        subset = [a for a in v['cases'] if a['route'] == route]
        pooled = v['pooled'][route]
        require(all(r['n'] == 352 for r in subset) and pooled['n'] == 352*len(groups)
                and sum(r['bad'] for r in subset) == pooled['bad']
                and max(r['maximum'] for r in subset) == pooled['maximum'], 'Retained histories')
        for r in [*subset, pooled]:
            require(0 < r['minimum'] <= r['median'] <= r['maximum'] and list(r['bounds']) == list(floors),
                    'Simulated dispersion')
            for key, blocks in r['bounds'].items():
                for mode, counts in zip(('full', 'relaxed'), blocks, strict=True):
                    h = floors[key][mode]
                    if h is None:
                        require(counts is None, 'No test for infeasible restrictions')
                        continue
                    n, b, u, scale = counts
                    require(0 <= b <= n <= r['n'] and b <= r['bad'] and 0 <= u <= r['n']-n
                            and scale == h[0]/r['maximum'] and (n == r['n']) == (r['maximum'] < h[0]),
                            'All and flagged exclusions')
                    if r is pooled:
                        j = int(mode == 'relaxed')
                        require([sum(p['bounds'][key][j][k] for p in subset) for k in range(3)] == counts[:3],
                                'Aggregate counts')
    return v


def run(base, night, archive, market, out, preview=False):
    private_directory(out)
    details, prices = solve(*inputs(base, night, archive))
    floors = summarize(details, prices)
    raw = raw_sd(details)
    cases, pooled, table = compare(market, floors, PREVIEW if preview else sm.CONFIG, raw)
    # The 22 omission-specific SDs remain private, as do all level witnesses.
    ranges = {k: {name: [y[0], min(y), max(y)] for name, y in x.items()} for k, x in raw.items()}
    info = dict(plan=PLAN, preview=preview, sha256_lf=fingerprints(FILES if preview else [*FILES, sm.OUT]),
                raw=ranges, floors=floors, cases=cases, pooled=pooled)
    return finish(out, validate(info, preview), {'bounds.csv': details, 'covariance.csv': prices,
                                                  'windows.csv': table})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('base', 'night', 'archive', 'market', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    require(not (args.preview and args.publish), 'No partial publication')
    result = run(args.base, args.night, args.archive, args.market, args.out, args.preview)
    if args.publish:
        write_json(OUT, result)
    print('Preview' if args.preview else 'Complete', len(result['cases'])//2, 'policies')
    for label, row in result['pooled'].items():
        print(label, row['n'], row['bad'], row['maximum'], row['bounds']['wide_free'])
