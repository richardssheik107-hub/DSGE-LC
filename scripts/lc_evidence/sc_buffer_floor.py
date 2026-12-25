"""#316. Finite month-end headroom with optional diversion, no future borrowing.

Exact arithmetic on stored decimals. Never convert ore weights or plant surveys
to LCE. Hydroxide enters only as a parameter times the smelting interval.
"""
import argparse
from fractions import Fraction as F
from math import ceil, floor
from pathlib import Path

from . import sc_feed as feed, sc_rawstock as stock, sc_switch as switch
from .record import (ROOT, VERIFY, check_hashes, fingerprints, finish, mapped, months,
                     private_directory, read, require, rows, write_json)

REF = ROOT/'references/lc_evidence_sc_buffer_floor_20261225.json'
OUT = VERIFY/REF.name
PLAN = read(REF)
DATES = months(*PLAN['months'])
LAGS = PLAN['lags']
FILES = [Path(__file__).resolve(), REF, feed.OUT, stock.OUT, switch.OUT]
ZERO = F(0)
ONE = F(1)


def sources():
    f = feed.validate(read(feed.OUT))
    r = stock.validate(read(stock.OUT))
    h = read(switch.OUT)
    check_hashes(h, switch.FILES)
    require(DATES == feed.TIMES == stock.TIMES and len(DATES) == 13 and LAGS == feed.PLAN['lags']
            and PLAN['q_half_t'] == feed.PLAN['q_half_t'] and PLAN['points'] == h['plan']['points']
            and switch.PLAN == h['plan'], 'Input conventions')
    return f, r, h


def archive(day):
    f, r, h = sources()
    a = mapped(rows(day/'精矿A/核验B/monthly.csv', f['local_sha256']['monthly.csv']), 'month')
    b = rows(day/'转产A/核验/checks.csv', h['local_sha256']['checks.csv'])
    c = rows(day/'原料库存A/核验B/screen.csv', r['local_sha256']['screen.csv'])
    oh = {(float(v['pt']), v['month']): v for v in b}
    signs = {(int(v['lag']), v['month']): v for v in c}
    require(list(a) == feed.DATES and len(oh) == len(b) == 58 and len(c) == len(signs) == 52,
            'Complete linked dates')
    panel = {}
    for pt in PLAN['points']:
        for ell in LAGS:
            for side in (-1, 0, 1):
                path = []
                for t in DATES:
                    m = feed.DATES[feed.DATES.index(t)-ell]
                    e, hrow, d = a[m], oh[pt, t], signs[ell, t]
                    q = F(a[t]['sc_t'])+side*PLAN['q_half_t']
                    z = F(e['smm_lce_t'])-side*F(e['smm_lce_half_t'])
                    low, high = F(hrow['joint_low']), F(hrow['joint_high'])
                    require(m == d['import_month'] and m >= '2025-03' and min(z, q, low) > 0
                            and low <= high and F(hrow['balance']) == F(a[t]['hydroxide_supply']),
                            'Calendar or common total')
                    if side:
                        require(q-z == F(d['q_minus_import_lo' if side < 0 else 'q_minus_import_hi']),
                                'Independent zero-extra comparison')
                    # The middle case never charges hydroxide. No chart midpoint is needed.
                    path.append((q, z, low if side < 0 else high if side > 0 else ZERO))
                screen = f['screen'][ell][['low', 'reported', 'high'][side+1]]
                cuts = segments(path)
                ratio = max(q/z for (i, j), (q, z, _) in cuts.items() if i == 0)
                require(abs(float(ratio)-screen['carry']) < 1.e-12, 'Prefix comparison with 291')
                panel[pt, side, ell] = cuts
    return panel, signs


def segments(path):
    """All inclusive contiguous sums, including the n zero-opening prefixes."""
    require(len(path) and all(q > 0 and m > 0 and h >= 0 for q, m, h in path), 'Nonnegative flows')
    out = {}
    for i in range(len(path)):
        q = m = h = ZERO
        for j in range(i, len(path)):
            dq, dm, dh = path[j]
            q, m, h = q+dq, m+dm, h+dh
            out[i, j] = q, m, h
    return out


def limits(cuts, capacity=None):
    """Minimum theta at alpha=0 and maximum alpha at theta=1. Optional finite B."""
    require(capacity is None or capacity >= 0, 'Negative capacity')
    ratios, headroom = {}, {}
    for (i, j), (q, m, h) in cuts.items():
        if i and capacity is None:
            continue
        bound = capacity if i else ZERO
        require(h > 0, 'Need a positive smelting quantity for the alpha limit')
        ratios[i, j] = (q-bound)/m
        headroom[i, j] = (m+bound-q)/h
    return max(ratios.values()), min(headroom.values())


def floor_stock(cuts, theta, alpha):
    """None means even infinite storage fails. Return every tie and a feasible minimum path."""
    require(ZERO <= theta <= ONE and alpha >= ZERO, 'Invalid coefficients')
    gaps = {ij: q+alpha*h-theta*m for ij, (q, m, h) in cuts.items()}
    if any(v > 0 for (i, j), v in gaps.items() if i == 0):
        return None
    B = max([ZERO, *(v for (i, j), v in gaps.items() if i > 0)])
    tight = [(i, j) for (i, j), v in gaps.items() if i > 0 and v == B]
    after = ZERO
    path = []
    for k in range(max(j for i, j in cuts), -1, -1):
        q, m, h = cuts[k, k]
        need = q+alpha*h
        before = max(ZERO, need+after-theta*m)
        accepted = need+after-before
        require(ZERO <= accepted <= theta*m and ZERO <= after <= B, 'Witness balance')
        path.append((before, accepted, need, after, theta*m-accepted))
        after = before
    require(after == 0 and max(v[3] for v in path) == B, 'Minimum opening and peak stocks')
    return B, tight, path[::-1]


def band(lo, hi=None, scale=1):
    hi = lo if hi is None else hi
    require(lo <= hi, 'Ordering')
    return [floor(lo*scale)/scale, ceil(hi*scale)/scale]


def spans(tight):
    return [[DATES[i], DATES[j]] for i, j in tight]


def triangle(family):
    """Certify a shared binding prefix and segment, not just a sample of parameter pairs."""
    theta = max(limits(v)[0] for v in family)
    alpha = min(limits(v)[1] for v in family)
    require(ZERO < theta < ONE and alpha > ZERO, 'No positive common region')
    vertices = [(ONE, ZERO), (theta, ZERO), (ONE, alpha)]
    support = [(ell, j) for ell, cuts in enumerate(family) for (i, j), (q, m, h) in cuts.items()
               if i == 0 and q == theta*m and q+alpha*h == m]
    require(support, 'Cannot interpolate the prefix constraint')
    # An affine cut attaining the maximum at all three vertices dominates
    # every other affine cut on the entire triangle by convexity.
    binding = []
    peaks = []
    for th, a in vertices:
        vals = [floor_stock(cuts, th, a) for cuts in family]
        peak = max(r[0] for r in vals)
        peaks.append(peak)
        binding.append({(ell, i, j) for ell, (b, tight, _) in enumerate(vals) if b == peak
                        for i, j in tight})
    common = sorted(set.intersection(*binding))
    require(common, 'No single common storage cut on this region')
    result = dict(theta_min=band(theta, scale=10**6), alpha_max=band(alpha, scale=10**6),
                  prefixes=[[lag, DATES[j]] for lag, j in support],
                  storage=[[lag, DATES[i], DATES[j]] for lag, i, j in common],
                  capacity=[band(v) for v in peaks])
    return vertices, result


def survey(signs, lag, ties):
    out = []
    for i, j in ties:
        if i != j:
            continue
        v = signs[lag, DATES[i]]
        require(v['status'] == 'gap', 'No strict single-month shortage')
        out.append(dict(month=DATES[i], before=DATES[i-1], source=v['import_month'],
                        mixed=v['mixed_sign'], mixed_wide=v['wide_sign'], external=v['ms_sign'],
                        external_checked=v['ms_checked'] == 'True'))
    return out


def run(day, out):
    data, signs = archive(day)
    paths, intervals, bands = [], [], []
    for pt in PLAN['points']:
        family = {side: [data[pt, side, lag] for lag in LAGS] for side in (-1, 1)}
        vertices, hard = triangle(family[1])
        _, easy = triangle(family[-1])
        panel = dict(pt=pt, favorable=easy, adverse=hard, lags=[])
        for lag in LAGS:
            printed, ties, _ = floor_stock(data[pt, 0, lag], ONE, ZERO)
            record = dict(lag=lag, zero_reported=band(printed), zero_dates=spans(ties),
                          survey=survey(signs, lag, ties))
            bounds, limits_by_side = {}, {}
            own_theta, own_alpha = limits(family[1][lag])
            evaluation = vertices + [(own_theta, ZERO), (ONE, own_alpha)]
            require(len(evaluation) == len(PLAN['vertices']) == 5, 'Common and own-lag points')
            for side in (-1, 1):
                cuts = family[side][lag]
                for (i, j), (q, m, h) in cuts.items():
                    intervals.append(dict(pt=pt, lag=lag, side=side, start=DATES[i], end=DATES[j],
                                          prefix=int(i == 0), tonnes_q=str(q), import_lce=str(m),
                                          smelted_oh=str(h)))
                _, cap = limits(cuts)
                limits_by_side[side] = cap
                prefix = [DATES[j] for (i, j), (q, m, h) in cuts.items() if i == 0 and q+cap*h == m]
                name = 'adverse' if side == 1 else 'favorable'
                tight, values = [], []
                for vertex, (th, a) in enumerate(evaluation):
                    B, active, path = floor_stock(cuts, th, a)
                    tight.append(active)
                    values.append(B)
                    for t, row in zip(DATES, path, strict=True):
                        paths.append(dict(pt=pt, lag=lag, side=side, vertex=vertex, month=t, theta=str(th),
                                          alpha=str(a), capacity=str(B), opening=str(row[0]), used=str(row[1]),
                                          demand=str(row[2]), closing=str(row[3]), diverted=str(row[4])))
                record[name] = dict(prefix=prefix, tight=[spans(k) for k in tight[:3]],
                                    own_tight=[spans(k) for k in tight[3:]])
                if side == 1:
                    persistent = sorted(set.intersection(*map(set, tight[:3])))
                    require(persistent, 'Need the full capacity envelope instead of interpolation')
                    record['persistent'] = spans(persistent)
                    record['adverse_vertex_t'] = [band(x) for x in values[:3]]
                bounds[side] = values
            require(bounds[-1][0] <= printed <= bounds[1][0], 'Reported case')
            record['alpha_range'] = band(limits_by_side[1], limits_by_side[-1], 10**6)
            ranges = [band(l, h) for l, h in zip(bounds[-1], bounds[1], strict=True)]
            record['buffer_at_vertices_t'] = ranges[:3]
            record['own'] = dict(theta_min=band(own_theta, scale=10**6),
                                 alpha_max=band(own_alpha, scale=10**6),
                                 buffer_at_limits_t=ranges[3:])
            panel['lags'].append(record)
        bands.append(panel)
    j = dict(sha256_lf=fingerprints(FILES), plan=PLAN, bands=bands,
             counts=dict(cuts=len(intervals), months=len(paths)))
    return finish(private_directory(out), validate(j), {'cuts.csv': intervals, 'paths.csv': paths})


def validate(v):
    check_hashes(v, FILES)
    require(v['plan'] == PLAN and [g['pt'] for g in v['bands']] == PLAN['points']
            and v['counts'] == dict(cuts=16*91, months=16*5*13), 'All input corners')
    for g in v['bands']:
        require([r['lag'] for r in g['lags']] == LAGS, 'Coverage')
        for side in ('adverse', 'favorable'):
            r = g[side]
            require(r['prefixes'] and r['storage'] and len(r['capacity']) == 3
                    and 0 < r['theta_min'][0] <= r['theta_min'][1] < 1
                    and 0 < r['alpha_max'][0] <= r['alpha_max'][1], 'Vertex support')
        for item in g['lags']:
            require(item['persistent'] and 0 < item['alpha_range'][0] <= item['alpha_range'][1]
                    and len(item['buffer_at_vertices_t']) == 3, 'Non-empty physical range')
            own = item['own']
            require(0 < own['theta_min'][0] <= own['theta_min'][1] <= g['adverse']['theta_min'][1]
                    and own['alpha_max'][0] == item['alpha_range'][0] >= g['adverse']['alpha_max'][0]
                    and len(own['buffer_at_limits_t']) == 2, 'Own-lag endpoints')
            for i, pair in enumerate(own['buffer_at_limits_t']):
                require(all(hi >= lo for hi, lo in zip(pair, item['buffer_at_vertices_t'][i+1], strict=True)),
                        'Own endpoint is no easier at the same corner')
            for i, (a, b) in enumerate(item['buffer_at_vertices_t']):
                require(0 < a <= b and b == item['adverse_vertex_t'][i][1]
                        and b <= g['adverse']['capacity'][i][1], 'Rounded capacity range')
    return v


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--day', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    result = run(args.day, args.out)
    if args.publish:
        write_json(OUT, result)
    else:
        require(result == read(OUT), 'Different certificate')
    print(result['counts'])
