"""Compare monthly LC purchase prices, daily quotes and restated customer-supplied inputs."""
import argparse
import os
from decimal import Decimal
from pathlib import Path
import re
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from . import price_clock as pc
from .record import (HERE, ROOT, VERIFY, check_hashes, close, digest, fingerprints,
                     finish, measurement, months, private_directory, read, require)

SCOPE = HERE / 'line_contract_scope.json'
CAT = ROOT / 'references/lc_evidence_line_contract_20261220.json'
OUT = VERIFY / 'lc_evidence_line_contract_20261220.json'
FILES = [*pc.FILES, pc.OUT, SCOPE, CAT, Path(__file__).resolve()]
PLAN = read(SCOPE)
DATES = months(*PLAN['period'])


def originals(src):
    paths = {}
    for key, item in read(CAT)['sources'].items():
        if item['used']:
            path = src / item['file']
            require(item['status'] == 200 and path.stat().st_size == item['size']
                    and digest(path) == item['sha256'], 'Check original PDF ' + key)
            paths[key] = path
    return paths


def compact(path, *pages):
    import pypdfium2 as pdf
    parts = []
    with pdf.PdfDocument(path) as doc:
        for number in pages:
            page = doc[number - 1]
            text = page.get_textpage()
            parts.append(re.sub(r'[\s,，]', '', text.get_text_bounded()))
            text.close()
            page.close()
    return '|'.join(parts)


def cents(value):
    return int(Decimal(value) * 100)


def quarterly(paths):
    """Consolidated statements only. Check YTD differences before deriving quarter flows."""
    for key, page, text in [
        ('anda_may', 7, '限定使用'), ('anda_may_audit', 12, '控制权'),
        ('anda_23ar', 111, '加权平均法'), ('anda_24ar', 107, '月末加权平均法'),
        ('anda_25ar', 89, '月末一次加权平均法'), ('wanrun_2024', 24, '单独编码'),
        ('wanrun_2024', 25, '剩余专供碳酸锂'), ('purchase2023', 3, '安全库存'),
        ('purchase2023', 24, '2299.38吨'), ('purchase2023', 25, '4.114.65'),
        ('wanrun_2023', 7, '提前向供应商提交采购订单')
    ]:
        require(text in compact(paths[key], page), f'Check {key} p{page}')
    changes = compact(paths['correction'], 3, 4, 5)
    annual = compact(paths['anda_23ar'], 12)
    require('相应部分碳酸锂的采购金额' in annual, 'Treatment')
    pairs = [('aq1', [11], 'nq1', [11]), ('ah1', [35, 36], 'nh1', [35, 36]),
             ('aq3', [12, 13], 'nq3', [13]), ('afy', [1], 'anda_23ar', [80])]
    rows, last, last_rev = [], 0, 0
    for i, (raw, left, net, right) in enumerate(pairs, 1):
        a = compact(paths[raw], *left)
        b = compact(paths[net], *right)

        def find(s, label, preliminary=False):
            prefix = '' if preliminary else '其中：'
            return cents(re.search(prefix + '营业' + label +
                                   r'(?:[五六]、注释3[45])?(\d+\.\d{2})', s)[1])
        gross, revised = find(a, '收入', i == 4), find(b, '收入')
        gap = gross - revised
        if i < 4:
            require(gap == find(a, '成本') - find(b, '成本'), 'YTD gross profit')
            require(changes.count('-' + str(Decimal(gap) / 100)) >= 2, 'Restatement')
        else:
            stated = re.search(r'营业收入和营业成本相应调减(\d+\.\d{2})元', annual)
            require(gap == cents(stated[1]), 'Annual joint correction')
        require(gap > last and gross > last_rev, 'Quarter direction')
        rows.append(dict(quarter=f'2023Q{i}', prior=raw, revised=net,
                         gross_ytd_cents=gross, net_ytd_cents=revised, ytd_gap_cents=gap,
                         quarter_gap_cents=gap-last, gross_revenue_share=(gap-last)/(gross-last_rev)))
        last, last_rev = gap, gross
    return rows


def anda(paths):
    from pypdf import PdfReader
    text = PdfReader(paths['purchase2023']).pages[4].extract_text()
    block = text.split('采购价格 变动比例')[1].split('注：')[0]
    lines = [s.split() for s in block.splitlines() if s.strip()]
    require('无锁量或锁价' in text and '不含税' in text, 'Price terms')
    require([int(x[0]) for x in lines] == list(range(1, 13)), 'Month sequence')
    eps = PLAN['anda_rounding_cny_t']
    output = []
    for j in (2, 4):
        series = np.array([round(float(x[j])*10000) for x in lines], dtype=float)
        pct = np.array([float(x[j+1].rstrip('%')) for x in lines[1:]])
        low = 100*((series[1:]-eps)/(series[:-1]+eps)-1)
        high = 100*((series[1:]+eps)/(series[:-1]-eps)-1)
        require(np.all((low <= pct+.005) & (high >= pct-.005)), 'Reported change/rounding')
        output.append(series)
    return output


def chart_pixels(raster, color):
    """Use pure pixels only, inside the plot. Collapse each x to the tightest two constraints."""
    c = PLAN['chart']
    require(raster.shape == (c['height'], c['width'], 3), 'Image shape')
    y, x = np.where((raster == c[color]).all(2))
    mask = (x > 80) & (y >= c['top']) & (y < 436)
    y, x = y[mask], x[mask]
    columns, idx = np.unique(x, return_inverse=True)
    lo = np.full(len(columns), np.inf)
    hi = np.full(len(columns), -np.inf)
    np.minimum.at(lo, idx, c['bottom'] - y)
    np.maximum.at(hi, idx, c['bottom'] - y)
    pos = np.clip((columns-c['first_x'])*11/(c['last_x']-c['first_x']), 0, 11)
    basis = np.maximum(0., 1.-abs(pos[:, None]-np.arange(12)))
    require(np.allclose(basis.sum(axis=1), 1.) and np.linalg.matrix_rank(basis) == 12, 'Chart coverage')
    return basis, lo, hi, len(y)



def solve(cost, A, b, bounds):
    # Keep standalone private runs single threaded. In a shared test process HiGHS
    # may have initialized its global scheduler before this module was imported.
    options = {'threads': 1} if __name__ == '__main__' or os.getenv('LC_ONE_THREAD') == '1' else {}
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=OptimizeWarning,
                                message='Unrecognized options detected.*threads.*')
        fit = linprog(cost, A_ub=A, b_ub=b, method='highs', bounds=bounds, options=options)
    require(fit.success and np.max(A@fit.x-b) < 1.e-6, 'LP failed or infeasible')
    return fit


def line_bounds(h, low, high, pixels):
    """Prices in chart-height pixels. At each x, the line must be near every observed y."""
    A = np.vstack((h, -h))
    b = np.r_[low+pixels, -high+pixels]
    limits = np.empty((len(h.T), 2))
    for i, unit in enumerate(np.eye(len(h.T))):
        for col, sign in enumerate((1, -1)):
            fit = solve(unit*sign, A, b, (0, 332))
            limits[i, col] = sign*fit.fun
    return limits


def wanrun(paths, market, spot):
    from pypdf import PdfReader
    raw = PdfReader(paths['wanrun_2023']).pages[5]
    raster = np.asarray(raw.images[0].image)
    c = PLAN['chart']
    price_per_pixel = c['top_price_cny_t']/(c['bottom'] - c['top'])
    h, lo, hi, n = chart_pixels(raster, 'orange')

    def error(p):
        y = h@p/price_per_pixel
        return float(max(np.max(y-lo), np.max(hi-y)))
    fit = dict(orange=n, anda_market_px=error(market), local_spot_px=error(spot))
    require(max(fit['anda_market_px'], fit['local_spot_px']) < min(c['pixels']), 'Chart axes')
    h, lo, hi, fit['blue'] = chart_pixels(raster, 'blue')
    fit['weakest_vertex_support'] = float(min(h.max(axis=0)))
    bands = {p: line_bounds(h, lo, hi, p)*price_per_pixel for p in c['pixels']}
    s = compact(paths['wanrun_2023'], 26)
    production, theory = map(float, re.search(r'产量(\d+\.\d{2})(\d+\.\d{2})', s).groups())
    tonnes, amount = map(float, re.search(
        r'实际采购碳酸锂(\d+\.\d{2})吨对应采购金额(\d+\.\d{2})万元', s).groups())
    close(production*.25, theory, .005)
    for band in bands.values():
        require(np.all((0 < band[:, 0]) & (band[:, 0] <= band[:, 1])) and
                band[:, 0].min() <= amount*1e4/tonnes <= band[:, 1].max(), 'Monthly and annual')
    fit.update(annual_proc_minus_theory_t=tonnes-theory, annual_ratio=tonnes/theory,
               annual_unit_cny_t=amount*1e4/tonnes)
    return bands, fit, (h, lo, hi, price_per_pixel)


def affine_error(lo, hi, price, eps):
    """Minimax residual, any common nonnegative scale and constant additive term.

    For scale s the admissible additive interval for month i is
    [p_i - eps - s*hi_i, p_i + eps - s*lo_i]. Minimize the gap between their
    envelopes at all nonnegative breakpoints. Verify with a separate primal LP.
    """
    edges = [0.]
    for x in (hi, lo):
        i, j = np.triu_indices(len(x), 1)
        ok = x[i] != x[j]
        cuts = (price[i]-price[j])[ok]/(x[i]-x[j])[ok]
        edges.extend(cuts[cuts >= 0])
    scales = np.array(edges)
    lower = np.max(price-eps-scales[:, None]*hi, axis=1)
    upper = np.min(price+eps-scales[:, None]*lo, axis=1)
    err = np.maximum((lower-upper)/2, 0.)
    i = int(np.argmin(err))
    u = np.ones_like(lo)
    A = np.vstack((np.c_[lo, u, -u], np.c_[-hi, -u, -u]))
    b = np.r_[price+eps, -price+eps]
    fit = solve([0., 0., 1.], A, b, [(0, None), (None, None), (0, None)])
    close(fit.fun, float(err[i]), 1.e-6)
    nonnegative = solve([0., 0., 1.], A, b, (0, None))
    require(nonnegative.fun + 1.e-6 >= fit.fun, 'Nested pricing constraints')
    cap = None
    if fit.fun <= 1.e-7:
        free = solve([0., -1.], A[:, :2], b, [(0, None), (None, None)])
        cap = float(free.x[1])
        require((cap >= 0) == (nonnegative.fun <= 1.e-7), 'Intercept sign')
    return dict(minimax_cny_t=float(err[i]), nonnegative_minimax=float(nonnegative.fun),
                highest_intercept_zero_error=cap)


def test_timing(lo, hi, price, eps):
    """Any convex average of quotes, weights may change freely month by month."""
    require(lo.shape == hi.shape == price.shape and np.all((hi >= lo) & (lo > 0))
            and eps >= 0 and min(price) > eps, 'Positive intervals')
    left, right = (price-eps)/hi, (price+eps)/lo
    best = max(int(np.sum((left <= k) & (right >= k))) for k in left)
    lower, upper = float(max(left)), float(min(right))
    s = np.sqrt(lower*upper)
    stats = dict(scale_lower=lower, scale_upper=upper, max_common=best,
                 min_log_slack=float(max(0., np.log(lower/upper)/2)),
                 unit_misses=int(np.sum((left > 1) | (right < 1))))
    close(max(0, np.log(lower/s), np.log(s/upper)), stats['min_log_slack'])
    require((lower <= upper) == (best == len(price)), 'Intersection')
    stats.update(affine_error(lo, hi, price, eps))
    return stats, left, right


def clocks(daily, purchase):
    sums, rows = [], []
    cal = months(daily[0]['month'], daily[-1]['month'])
    by_month = {m: np.array([float(r['P']) for r in daily if r['month'] == m and r['P']])
                / PLAN['quote_divisor_scenario'] for m in cal}
    for back, lead in PLAN['lag_lead_months']:
        quotes = []
        for m in DATES:
            i = cal.index(m)
            require(i >= back and i+lead < len(cal), 'Calendar')
            selected = [by_month[v] for v in cal[i-back:i+lead+1]]
            require(all(len(v) > 0 for v in selected), 'Monthly coverage')
            quotes.append(np.concatenate(selected))
        lo = np.array([min(v) for v in quotes])
        hi = np.array([max(v) for v in quotes])
        result, left, right = test_timing(lo, hi, purchase, PLAN['anda_rounding_cny_t'])
        sums.append(dict(back=back, lead=lead, lower_driver=DATES[np.argmax(left)],
                         upper_driver=DATES[np.argmin(right)], **result))
        for i, m in enumerate(DATES):
            rows.append(dict(month=m, back=back, lead=lead, low=lo[i], high=hi[i],
                             scale_low=left[i], scale_high=right[i], unit_fit=left[i] <= 1 <= right[i]))
    return sums, rows, [by_month[m] for m in DATES]


def extrema(g, cpi, lo, hi):
    """Exact over the rectangular relaxation. Cross-check every corner on the data window."""
    require(len(cpi) == len(g)+1 == len(lo) == len(hi) and min(lo) > 0
            and min(cpi) > 0 and np.all(hi >= lo), 'Slope intervals')
    u = pc.coefficients(g)
    a, b = np.log(lo/cpi), np.log(hi/cpi)
    left, right = u@np.where(u > 0, a, b), u@np.where(u > 0, b, a)
    idx = np.flatnonzero(lo != hi)
    require(len(idx) <= 12, 'Only the twelve documented months may change')
    vertex = np.tile(a, (2**len(idx), 1))
    bits = np.arange(len(vertex))[:, None] >> np.arange(len(idx)) & 1
    vertex[:, idx] = np.where(bits, b[idx], a[idx])
    q = g-g.mean()
    direct = np.diff(vertex, axis=1)@q/(q@q)
    close(min(direct), left, 1e-10)
    close(max(direct), right, 1e-10)
    return float(left), float(right)


def sensitivity(panel, market, purchase, quotes, bands):
    def col(k):
        return np.array([float(r[k]) for r in panel])
    cpi, spot = col('cpi'), col('monthly_spot') / PLAN['quote_divisor_scenario']
    idx = np.array([r['month'] in DATES for r in panel])
    eps = PLAN['anda_rounding_cny_t']
    observed = dict(spot=spot[idx], market=market, anda=purchase)
    daily = np.array([(min(x), max(x)) for x in quotes])
    series = dict(book_t=col('book_t'), lfp_t=col('lfp_t'), supply=col('book_t')+col('net_t'))
    require(series.keys() == PLAN['series'].keys(), 'Quantity set')
    scores, bounds = [], []
    for window in ('2023', 'panel'):
        keep = idx if window == '2023' else np.ones_like(idx)
        for name, q in series.items():
            require(min(q) > 0, 'Physical volumes')
            g = np.diff(np.log(q[keep]))
            for key, x in observed.items():
                r = spot.copy()
                r[idx] = x
                delta = np.diff(np.log(r[keep]/cpi[keep]))
                scores.append(dict(window=window, quantity=name, changes=len(g), price=key,
                                   slope=float(np.cov(delta, g)[0, 1]/np.var(g, ddof=1)),
                                   corr=float(np.corrcoef(delta, g)[0, 1])))
            for px, band in bands.items():
                for a, w in PLAN['firm_multiplier_pairs']:
                    low = np.minimum((purchase-eps)*a, band[:, 0]*w)
                    high = np.maximum((purchase+eps)*a, band[:, 1]*w)
                    for flag in ('buyers', 'plus_month', 'plus_day'):
                        if flag == 'plus_month':
                            low = np.minimum(low, np.minimum(spot[idx], market-eps))
                            high = np.maximum(high, np.maximum(spot[idx], market+eps))
                        if flag == 'plus_day':
                            low, high = np.minimum(low, daily[:, 0]), np.maximum(high, daily[:, 1])
                        lo, hi = spot.copy(), spot.copy()
                        lo[idx], hi[idx] = low, high
                        left, right = extrema(g, cpi[keep], lo[keep], hi[keep])
                        bounds.append(dict(window=window, quantity=name, pixels=px, mode=flag,
                                           anda_multiplier=a, wanrun_multiplier=w,
                                           low=left, high=right))
    summary = []
    for win in ('2023', 'panel'):
        for name in series:
            for flag in ('buyers', 'plus_month', 'plus_day'):
                cases = [x for x in bounds if x['window'] == win and x['quantity'] == name
                         and x['mode'] == flag]
                core = cases[0]
                require(core['pixels'] == 9 and core['anda_multiplier'] == core['wanrun_multiplier']
                        == 1, 'Reported case')
                summary.append(dict(window=win, quantity=name, mode=flag, low=core['low'],
                                    high=core['high'], low_any=min(x['low'] for x in cases),
                                    high_any=max(x['high'] for x in cases)))
    return scores, bounds, summary


def joint_daily(geometry, data, band, daily_lo, daily_hi):
    """Enforce all monthly blue-line constraints for the close-to-zero annual diagnostic.

    In minimizing the log-price slope, each month can choose the extremal
    non-blue price, or the blue vertex. Enumerate ambiguous assignments.
    Blue log terms with positive coefficients lie above their secants, and
    those with negative coefficients above their tangents. A feasible dual
    gives a lower bound, and a primal price path gives the upper bound.
    """
    from itertools import product

    H, L, U, scale = geometry
    px = PLAN['chart']['pixels'][0]
    A, b = np.vstack((H, -H)), np.r_[L+px, -U+px]
    cal = [x for x in data if x['month'] in DATES]
    cpi = np.array([float(x['cpi']) for x in cal])
    g = np.diff(np.log([float(x['book_t']) for x in cal]))
    u = pc.coefficients(g)
    lo, hi = band.T
    cap = np.where(u > 0, daily_lo, daily_hi)
    ambiguous = (lo < cap) & (cap < hi)
    chosen = np.where(u > 0, cap >= hi, cap <= lo)
    outer, inner = np.inf, np.inf
    for mask in product([False, True], repeat=int(sum(ambiguous))):
        chosen[ambiguous] = mask
        slopes = np.where(u > 0, u*np.log(hi/lo)/(hi-lo), u/hi)*chosen
        constant = u@np.log(np.where(chosen, hi, cap)/cpi) - slopes@hi
        fit = solve(slopes*scale, A, b, list(zip(lo/scale, hi/scale)))
        y = np.minimum(fit.ineqlin.marginals, 0.)
        remainder = slopes*scale - A.T@y
        lower = constant + y@b + np.minimum(remainder*lo/scale, remainder*hi/scale).sum()
        close(lower, constant+fit.fun, 1.e-7)
        outer = min(outer, lower)
        w = fit.x*scale
        candidate = np.where(u > 0, np.minimum(w, cap), np.maximum(w, cap))
        score = u@np.log(candidate/cpi)
        if score < inner:
            inner = score
            witness = w, candidate
    w, price = witness
    close(inner, np.cov(g, np.diff(np.log(price/cpi)))[0, 1]/np.var(g, ddof=1), 1e-9)
    require(outer <= inner+1.e-8 and max(A@(w/scale)-b) < 1e-6, 'Joint witness')
    return dict(lower=float(outer), feasible=float(inner), cases=2**int(sum(ambiguous)),
                pixels=px, non_blue_months=int(sum(w != price))), [
        dict(month=m, blue=w[i], alternative=cap[i], chosen=price[i])
        for i, m in enumerate(DATES)]


def compute(base, src):
    old = pc.validate(read(pc.OUT))
    paths = originals(src)
    quarters = quarterly(paths)
    market, purchase = anda(paths)
    data = pc.po.sp.sc.panel(base)
    require([r['month'] for r in data] == months(*PLAN['panel']), 'Quantity sample')
    home = base / '第一阶段_产业依据与方程检验/研究复核'
    daily = measurement(home, 'daily_local.csv', '计算结果')
    require(len(daily) == old['n'] and sum(bool(r['P']) for r in daily) == old['nonempty']
            and [r['date'] for r in daily] == sorted(set(r['date'] for r in daily)), 'Quote support')
    windows, price_info, quotes = clocks(daily, purchase)
    spot = np.array([np.mean(x) for x in quotes])
    for p, r in zip(spot, [x for x in data if x['month'] in DATES]):
        close(float(r['monthly_spot']), p*PLAN['quote_divisor_scenario'], 1.e-6)
    bands, figure, geometry = wanrun(paths, market, spot)
    scores, bounds, envelope = sensitivity(data, market, purchase, quotes, bands)
    close(scores[9]['slope'], old['measures'][0]['slope'], 1.e-9)
    raw = [dict(month=m, market=market[i], anda=purchase[i], spot=spot[i], quotes=len(quotes[i]),
                wanrun_lo=band[i, 0], wanrun_hi=band[i, 1], pixels=px)
           for px, band in bands.items() for i, m in enumerate(DATES)]
    eps = PLAN['anda_rounding_cny_t']
    alt_low = np.minimum.reduce((purchase-eps, market-eps, [min(x) for x in quotes]))
    alt_high = np.maximum.reduce((purchase+eps, market+eps, [max(x) for x in quotes]))
    joint, witness = joint_daily(geometry, data, bands[9], alt_low, alt_high)
    require(joint['lower'] >= envelope[2]['low'] - 1.e-7, 'Relaxed bound')
    match = np.sign(np.diff(market)) == np.sign(np.diff(purchase))
    require(min(abs(np.diff(market))) > 2*eps and min(abs(np.diff(purchase))) > 2*eps,
            'Direction identified despite rounding')
    bands_report = [dict(pixels=p, apr_low=band[3, 0], apr_high=band[3, 1],
                         may_low=band[4, 0], may_high=band[4, 1],
                         may_growth_lower=band[4, 0]/band[3, 1]-1,
                         may_growth_upper=band[4, 1]/band[3, 0]-1)
                    for p, band in bands.items()]
    flows = [{k: x[k] for k in ('quarter', 'quarter_gap_cents', 'gross_revenue_share')}
             for x in quarters]
    summary = dict(originals=len(paths), quarters=flows, joint_daily=joint,
                   annual_gross_share=quarters[-1]['ytd_gap_cents']/quarters[-1]['gross_ytd_cents'],
                   market_max_abs_cny_t=float(max(abs(market-spot))),
                   within_rounding=int(sum(abs(market-spot) <= eps)),
                   same_direction=int(sum(match)), reversal=[DATES[i+1] for i in np.flatnonzero(~match)],
                   anda_may_growth_upper=(purchase[4]+eps)/(purchase[3]-eps)-1,
                   windows=windows, chart=figure, wanrun_apr_may=bands_report, scores=scores,
                   bounds_checked=len(bounds), envelope=envelope)
    tables = {'joint_witness.csv': witness, 'firms.csv': raw, 'quarterly.csv': quarters, 'price_support.csv': price_info,
              'timing.csv': windows, 'slopes.csv': scores, 'extrema.csv': bounds}
    return summary, tables


def validate(record):
    check_hashes(record, FILES)
    m = record['summary']
    require(record['design'] == PLAN and m['originals'] == 16, 'Plan or sources')
    items = read(CAT)['sources'].values()
    require(sum(x['used'] for x in items) == m['originals'] and
            all(not x['used'] or (len(x['sha256']) == 64 and x['status'] == 200
                and x['url'].startswith('https://static.cninfo.com.cn/finalpage/')) for x in items),
            'Source catalogue')
    require(len(m['quarters']) == 4 and sum(x['quarter_gap_cents'] for x in m['quarters'])
            == 192273625188, 'Customer inputs')
    require(m['same_direction'] == 10 and m['reversal'] == ['2023-05']
            and m['anda_may_growth_upper'] < 0 and len(m['wanrun_apr_may']) == 3
            and min(x['may_growth_lower'] for x in m['wanrun_apr_may']) > 0, 'Price signs')
    require([[v['back'], v['lead']] for v in m['windows']] == PLAN['lag_lead_months']
            and m['windows'][0]['minimax_cny_t'] > 0 and all(
                (w['max_common'] == 12) == (w['scale_lower'] <= w['scale_upper'])
                for w in m['windows']), 'Pricing clocks')
    require(len(m['scores']) == len(m['envelope']) == 18 and m['bounds_checked'] == 378
            and all(r['low_any'] <= r['low'] <= r['high'] <= r['high_any']
                    for r in m['envelope']), 'Bounds')
    return m


def run(base, src, out):
    sig = fingerprints(FILES)
    result, tables = compute(base, src)
    record = dict(design=PLAN, sha256_lf=sig, summary=result)
    validate(record)
    return finish(private_directory(out), record, tables)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ('base', 'src', 'out'):
        parser.add_argument('--'+label, type=Path)
    args = parser.parse_args()
    require(bool(args.base) == bool(args.src) == bool(args.out), 'Supply all three paths or none')
    r = run(args.base, args.src, args.out) if args.base else read(OUT)
    print(validate(r)['envelope'][0])
