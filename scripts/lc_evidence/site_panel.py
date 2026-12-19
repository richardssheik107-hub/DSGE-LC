"""Firm production, tolling and an indexed lepidolite procurement scenario. No model changes."""
import argparse
from pathlib import Path
import re

import numpy as np

from . import price_clock as pc
from .record import (HERE, ROOT, VERIFY, check_hashes, close, digest, finish, fingerprints,
                     measurement, months, private_directory, read, require)

SCOPE = HERE / 'site_panel_scope.json'
CAT = ROOT / 'references/lc_evidence_site_panel_20261220.json'
OUT = VERIFY / 'lc_evidence_site_panel_20261220.json'
OLD = ROOT / 'references/lc_phase1_supplement_sources_20261217.csv'
FILES = [*pc.FILES, pc.OUT, SCOPE, CAT, OLD, Path(__file__).resolve()]
PLAN = read(SCOPE)


def archive(base, src):
    import pypdfium2 as pdf
    paths = {}
    for name, r in read(CAT)['sources'].items():
        if not r['used']:
            continue
        folder = src
        if name == 'RH2023':
            folder = base / '第一阶段_产业依据与方程检验/研究复核/缺口补采_20261217/企业与气价/原件'
            require(r['sha256'] in OLD.read_text('utf8'), 'Previously acquired filing')
        path = folder / r['file']
        require(path.stat().st_size == r['size'] and digest(path) == r['sha256'], name)
        paths[name] = path

    def text(name, *pages):
        results = []
        with pdf.PdfDocument(paths[name]) as doc:
            for n in pages:
                page = doc[n-1]
                t = page.get_textpage()
                results.append(re.sub(r'[\s,]', '', t.get_text_bounded()))
                t.close()
                page.close()
        return '|'.join(results)
    return text


def plant(text):
    p = text('kl23ask', 28)
    s = text('kl23ask', 44)
    for term in ('二季度公司因碳酸锂产线建设进度延迟，未实施采购', '工业级碳酸锂价格',
                 '款到40日发货', '使用库存锂云母及自有矿满足生产，未采购入库锂云母'):
        require(term in s, 'Settlement and receipt scope')
    prices = [int(x) for x in re.findall(r'1\.6-1\.7%的锂云母不含税平均价格(\d+)元/吨', s)]
    require(len(prices) == 3 and '平均价格5593元/吨' in s, 'Keep grades separate')
    require('约35吨' in p and '2023年10月开始产出' in p and '产能利用率仅44%' in p, 'Trial period')
    require('设备（焙烧、卤水、沉锂）全部到位' in text('kl23project', 1), 'Original timing')
    require('12月实现全面达产' in text('kl23f', 12), 'Annual narrative')
    q = int(re.search(r'四季度碳酸锂实现产量(\d+)吨', s)[1])
    close(q/(10000/4)*100, 44., .5)
    sc = PLAN['supply_scenario']
    best = sc['upper_cny']/(prices[-1]-PLAN['price_error_cny_t'])
    need = q-sc['rounding_tonnes']
    return prices, dict(output_t=q, grade_check=5593, capacity_pct=q/(10000/4)*100,
                        break_even_input_t_t=best/need,
                        shortfall_t_at35=need-best/35, shortfall_t_at34=need-best/34)


def firm(text):
    ar = []
    for name, rev, vol in [('kl23f', 23, 24), ('kl24f', 21, 22), ('kl25f', 24, 25)]:
        a = text(name, rev)
        b = text(name, vol)
        y, cost = map(float, re.search(r'锂电材料(\d+\.\d{2})(\d+\.\d{2})', a).groups())
        if name == 'kl25f':
            qty, sales, stock = map(float, re.search(
                r'碳酸锂吨(\d+\.\d{2})(\d+\.\d{2})(\d+\.\d{2})', b).groups())
        else:
            qty, sales, stock = map(float, re.search(
                r'碳酸锂吨(\d{4})(\d{4})(\d+\.\d{2})', b).groups())
        ar.append(dict(year=2000+int(name[2:4]), q=qty, sales=sales, stock=stock,
                       revenue=y, cost=cost, mixed_unit=y/sales))
    a, b, c = ar
    p = text('kl2025', 28)
    split = re.findall(r'自产碳酸锂(\d+)吨，代加工碳酸锂(\d+)吨', p)
    require(len(split) == 2 and '主动采取收缩产能' in p, 'Tolling coverage')
    for x, pair in zip([c, b], split):
        x['own'], x['toll'] = map(int, pair)
        close(x['own']+x['toll'], x['q'], 1.)
    a.update(own='', toll='')
    h1, h2 = map(int, re.search(r'上半年产量(\d+)吨，下半年产量(\d+)吨', p).groups())
    close(h1+h2, c['q'], 1.)
    # All 2025 prices in the first numeric column. Ignore 2026+ assumptions.
    y = text('kl2025', 33)
    cost = text('kl2025', 34)
    require('剔除固有折旧摊销成本' in text('kl2025', 35), 'Fixed cost boundary')
    fees = []
    for key in ('碳酸锂', '受托加工'):
        ix = y.split('主营收入-'+key)[1]
        jx = cost.split('主营成本-'+key)[1]
        revenue = round(float(re.match(r'(\d+\.\d{2})', ix)[1])*10000)
        tonnes = float(re.search(r'销售数量\(吨\)(\d+\.\d{2})', ix)[1])
        price = float(re.search(r'不含税单价（元/吨）(\d+\.\d{2})', ix)[1])
        spend = round(float(re.match(r'(\d+\.\d{2})', jx)[1])*10000)
        unit = float(re.search(r'单位成本（元/吨）(\d+\.\d{2})', jx)[1])
        margin = float(re.search(r'毛利率(-?\d+\.\d{2})%', jx)[1])
        close(price, revenue/tonnes, .01)
        close(unit, spend/tonnes, .01)
        fees.append(dict(label=key, sales=tonnes, revenue=revenue, cost=spend, price=price,
                         unit=unit, gm_reported=margin, gm_recomputed=100*(1-spend/revenue)))
    for k in ('sales', 'cost', 'revenue'):
        close(sum(z[k] for z in fees), c[k], .01 if k == 'sales' else 100.)
    own, fee = fees
    wt = fee['sales']/c['sales']
    close((1-wt)*own['price']+wt*fee['price'], c['mixed_unit'], .04)
    close(own['gm_reported'], own['gm_recomputed'], .005)
    detail = text('kl25f', 25).split('锂电材料原材料')[1].split('小计')[0]
    require('人工成本' in detail and '制造费用' in detail and '燃料动力' in detail, 'Costs')
    costs = [r for r in re.split('人工成本|制造费用|燃料动力', detail)]
    values = np.array([list(map(float, re.match(r'(\d+\.\d{2})\d+\.\d{2}(\d+\.\d{2})', z).groups()))
                       for z in costs])
    close(values[:, 0].sum(), c['cost'], .02)
    close(values[:, 1].sum(), b['cost'], .02)
    # Bound from stock continuity under common custody. No claim on actual ownership.
    room = 2.  # Conservative combined allowance for rounding in two annual statements, tonnes.
    early_lo = max(0., b['toll']-b['stock']-room)
    early_hi = b['toll']+a['stock']+room
    adjacent_min = max(0., fee['sales']-c['toll']-room)
    require(adjacent_min <= b['stock']+room, 'Opening inventory feasibility')
    unit_gap = own['price']-fee['price']
    reweight = [(wt-s/b['sales'])*unit_gap for s in (early_hi, early_lo)]
    result = dict(own_change_t=c['own']-b['own'], toll_change_t=c['toll']-b['toll'],
                  offset=(c['toll']-b['toll'])/(b['own']-c['own']),
                  h2_change=h2/h1-1, h1=h1, h2=h2, sales_toll_share=wt,
                  actual_avg_drop=b['mixed_unit']-c['mixed_unit'],
                  sold2024_toll_range=[early_lo, early_hi], opening2025_toll_min=adjacent_min,
                  mix_at_final_prices=reweight,
                  allocated_cost_minus_fee=fee['unit']-fee['price'],
                  turnover_inventory_diff=[v['stock']+u['q']-u['sales']-u['stock']
                                            for v, u in ((a, b), (b, c))],
                  raw_per_sold_change=values[0, 0]/c['sales']/(values[0, 1]/b['sales'])-1,
                  overhead_per_sold_change=values[2, 0]/c['sales']/(values[2, 1]/b['sales'])-1)
    return ar, fees, result


def ronghui(text):
    book = text('rh3', 214, 215)
    plant = text('rh3', 224, 225)
    lines = []
    require('共线产能8000吨' in book and '生产线产能利用率' in plant, 'Shared nameplate')
    for key, label, cap in [('电池级碳酸锂8000注1', '电池级', 8000), ('高纯碳酸锂1500', '高纯', 1500)]:
        pairs = re.findall(key+r'(\d+\.\d{2})(\d+\.\d{2})', book)
        require(len(pairs) == 4, label)
        line = plant.split('（1）电池级碳酸锂产线')[1] if cap == 8000 else plant.split('高纯碳酸锂产量（吨）')[1]
        line = line.split('产能利用率')[1]
        utils = re.findall(r'(\d+\.\d{2})%', line)[:4]
        for period, row, pct in zip(('2021H1', '2020', '2019', '2018'), pairs, utils):
            q, sales = map(float, row)
            u = 100*q/(cap/2 if period == '2021H1' else cap)
            close(u, float(pct), .01)
            lines.append(dict(period=period, label=label, capacity_year=cap,
                              q=q, sales=sales, utilization_reported=float(pct), recomputed=u))
    require(len(lines) == 8, 'Line coverage')
    # Different IPO vintages disclose different 2020 battery-grade output.
    higher = text('RH2023', 116)
    revised = re.search(r'电池级碳酸锂8000(\d+\.\d{2})(\d+\.\d{2})', higher)
    close(float(revised[2]), lines[1]['sales'])
    old = text('rh3', 420).split('月份销量（吨）主营业务收入（万元）')[1]
    qty, rev = map(float, re.search(r'合计(\d+\.\d{2})(\d+\.\d{2})', old).groups())
    sales = []
    for m in range(7, 13):
        z = re.search(str(m)+r'月(\d+\.\d{2})(\d+\.\d{2})', old)
        amount, cash = map(float, z.groups())
        sales.append(dict(month=f'2020-{m:02}', sales=amount, revenue_10k=cash, unit=cash*10000/amount))
    close(sum(x['sales'] for x in sales), qty, .035)
    close(sum(x['revenue_10k'] for x in sales), rev, .035)
    close(qty+2679.90, lines[1]['sales']+lines[5]['sales'], .02)
    require('8709.26' in text('rh3', 216), 'Combined 2020 sales')
    f = text('rh3', 259)
    for a in ('31636.82', '19635.74', '9306.53', '8802.85', '净额法'):
        require(a in f, 'Processing revenue and cost boundary')
    out = dict(annual_sales_2020_t=qty+2679.90, h2_sales_t=qty, h2_revenue_10k=rev,
               h2_unit_cny_t=rev*10000/qty, reported_change_t=float(revised[1])-lines[1]['q'],
               half_over_nominal_t=lines[0]['q']-4000, half_under_nominal_t=750-lines[4]['q'],
               fee_change=31636.82/19635.74-1, unit_cost_change=9306.53/8802.85-1)
    return lines, sales, out


def support(groups, grades, error):
    require(len(groups) == len(grades) > 0 and min(grades) > error >= 0
            and all(len(k) and min(k) > 0 for k in groups), 'Quote support')
    return (max((p-error)/max(x) for p, x in zip(grades, groups)),
            min((p+error)/min(x) for p, x in zip(grades, groups)))


def quarter_sets(v):
    return [v[j:j+3] for j in (0, 6, 9)]


def envelope(u, p, cpi, profiles, low, high, varying, bins):
    """A conservative lower bound over shared timing mixtures with limited deviations.

    u is a vector of log-price slope coefficients. Conditional on a positive
    conversion factor, the worst independent timing for each month uses the high
    industrial quote where u>0 and the low otherwise. For the common part,
    use a Jensen gap bound on all convex combinations, including each subrange's
    two coefficient endpoints. This relaxes quarter restrictions, never tightens them.
    """
    require(0 <= varying <= 1 and bins > 0 and 0 < low <= high, 'Mixture limits')
    bad = np.where(u > 0, profiles.max(axis=0), profiles.min(axis=0))
    quotes = (1-varying)*profiles + varying*bad
    require(np.all(p-high*quotes > 0) and min(cpi) > 0, 'Positive spread')
    left = np.log((p-low*quotes)/cpi)
    bound, atom = np.inf, np.inf
    for k in np.linspace(low, high, bins+1)[1:]:
        right = np.log((p-k*quotes)/cpi)
        delta = (left.max(axis=0)-right.min(axis=0))**2/8
        score = min((left@u).min(), (right@u).min())
        atom = min(atom, score)
        bound = min(bound, score+np.minimum(0., u)@delta)
        left = right
    return float(bound), float(atom)


def witness(u, p, cpi, profiles, prices, growth):
    """Deliberately use realized signs to find an admissible adversarial sequence, not a forecast."""
    choice = np.where(u > 0, profiles.max(axis=0), profiles.min(axis=0))
    l, h = support(quarter_sets(choice), prices, 0.)
    require(l <= h, 'Adverse path must be a valid quarter match')
    k = (l+h)/2
    w = np.zeros(len(choice))
    for j, q in enumerate((0, 6, 9)):
        v = choice[q:q+3]
        a, b = np.argmin(v), np.argmax(v)
        w[q+b] = (prices[j]/k-v[a])/(v[b]-v[a])
        w[q+a] = 1-w[q+b]
        close(w[q:q+3]@v*k, prices[j])
    require(w.min() >= 0, 'Nonnegative weights')
    residual = np.log((p-35*1.13*k*choice)/cpi)
    direct = np.cov(np.diff(residual), growth)[0, 1] / np.var(growth, ddof=1)
    close(direct, u@residual, 1.e-10)
    return float(k), float(direct), choice, w


def fixed_input_bound(cpi, prices, error):
    """Conditional on passing through purchase prices with no stock/sourcing buffer.

    z_t = .75 z_{t-1} ± .01 with |z|<=.04 implies an n-month fall at most
    .08*(1-.75**n). Allow arbitrary purchase weights within Q1 and Q4.
    """
    feasible = []
    for a in range(3):
        for b in range(9, 12):
            ratio = (prices[2]+error)/(prices[0]-error)*cpi[a]/cpi[b]
            upper = .08*(1-.75**(b-a))
            feasible.append((ratio, upper))
    return dict(max_real_ratio=max(x[0] for x in feasible),
                max_model_drop=max(x[1] for x in feasible),
                max_early_share=(1-np.exp(-max(x[1] for x in feasible)))
                /(1-max(x[0] for x in feasible)))



def lag_envelope(growth, p, cpi, profiles, k_lo, k_hi, example):
    """Allow delayed use in first differences of real levels, including negative spreads.

    Conditional on a quote rank, release lag and deflator date, a linear
    functional of the spread reaches its minimum at a coefficient endpoint.
    A convex mixture cannot go below the smallest such value.
    """
    lags = PLAN['use_lags']
    trim = max(lags)
    require(len(growth) == len(p)-trim-1 and profiles.shape[1] == len(p), 'Lag support')
    u = pc.coefficients(growth)
    real_p = p[trim:]/cpi[trim:]
    checks = []
    for lag in lags:
        periods = slice(trim-lag, len(p)-lag)
        for when in ('use', 'delivery'):
            deflator = cpi[trim:] if when == 'use' else cpi[periods]
            raw = profiles[:, periods]/deflator
            grid = np.vstack((real_p-k_lo*raw, real_p-k_hi*raw))
            scores = grid@u
            centered = growth-growth.mean()
            cov = (np.diff(grid, axis=1)@centered)/(centered@centered)
            require(np.max(abs(scores-cov)) < 1.e-7, 'OLS check')
            row = real_p-example[0]*example[1][periods]/deflator
            checks.append(dict(lag=lag, deflator=when, n=len(row), low=float(scores.min()),
                               high=float(scores.max()), example_slope=float(row@u),
                               example_negative=int(np.sum(row < 0)),
                               example_corr=float(np.corrcoef(growth, np.diff(row))[0, 1])))
    return checks


def compute(base, src):
    old = pc.validate(read(pc.OUT))
    text = archive(base, src)
    prices, unit = plant(text)
    years, fees, mix = firm(text)
    lines, sales, rh = ronghui(text)
    unit['unallocated_2023_t'] = years[0]['q']-unit['output_t']
    home = base / '第一阶段_产业依据与方程检验/研究复核'
    daily = measurement(home, 'daily_local.csv', '计算结果')
    require(len(daily) == old['n'] and [r['date'] for r in daily]
            == sorted(set(r['date'] for r in daily)), 'Daily uniqueness')
    calendar = months(*PLAN['period'])
    data = [r for r in pc.po.sp.sc.panel(base) if r['month'] in calendar]
    require([x['month'] for x in data] == calendar, 'Calendar')
    def col(k):
        return np.array([float(x[k]) for x in data])
    prices_daily = [[x for x in daily if x['month'] == m and x['P']] for m in calendar]
    for group, v in zip(prices_daily, col('monthly_spot')):
        close(np.mean([float(x['P']) for x in group]), v, 1.e-6)
        require(all(x['industrial'] and float(x['industrial']) > 0 for x in group), 'Matching dates')
    iq = [np.array([float(x['industrial']) for x in group]) for group in prices_daily]
    groups = [np.concatenate(t) for t in quarter_sets(iq)]
    profiles = np.array([x for _, x in pc.common(iq)])
    eps = PLAN['price_error_cny_t']
    left, right = support(groups, prices, eps)
    require(left < right, 'Quarter-feasible scale')
    avg = np.array([v.mean() for v in iq])
    ranks = [support(quarter_sets(v), prices, eps) for v in profiles]
    n = sum(bool(a <= b) for a, b in ranks)
    base_range = support(quarter_sets(avg), prices, eps)
    require(base_range[0] < base_range[1], 'Equal-day case with arbitrary monthly tonnage')
    spend = [dict(quarter=z, grade='1.6-1.7', price=price, quote_days=len(d),
                  ratio_all_days=price/d.mean(), min_scale=(price-eps)/d.max(),
                  max_scale=(price+eps)/d.min())
             for z, price, d in zip(PLAN['quarters'], prices, groups)]
    a, b = PLAN['ore_tonnes_scenario']
    x, y = PLAN['conversion_interval']
    low, high = a*x*left, b*y*right
    test = dict(quarters=PLAN['quarters'], support=[left, right], common_profiles=len(profiles),
                possible_profiles=n, unit_range=[low, high], quote_days=[len(v) for v in groups],
                monthly_uniform=base_range, fixed_input=fixed_input_bound(col('cpi'), prices, eps))
    mid = float(sum(base_range)/2)
    require(all(min(v)*mid <= price <= max(v)*mid
                for v, price in zip(quarter_sets(avg), prices)), 'Nonempty monthly-mean example')
    test['example_k'] = mid
    lag_checks = []
    skip = max(PLAN['use_lags'])
    for key in PLAN['outputs']:
        g = np.diff(np.log(col(key)[skip:]))
        checks = lag_envelope(g, col('monthly_spot'), col('cpi'), profiles, low, high,
                              (35*1.13*mid, avg))
        lag_checks.extend(dict(output=key, **z) for z in checks)
    bounds, witness_rows, slopes = [], [], []
    for count in PLAN['windows']:
        p = col('monthly_spot')[:count]
        cpi = col('cpi')[:count]
        v = profiles[:, :count]
        for key in PLAN['outputs']:
            growth = np.diff(np.log(col(key)[:count]))
            u = pc.coefficients(growth)
            k, negative, chosen, weights = witness(u, p, cpi, v, prices, growth)
            for i in range(count):
                witness_rows.append(dict(n=count, output=key, month=calendar[i], price=p[i],
                                         chosen=chosen[i], rate=k, quarter_share=weights[i],
                                         cpi=cpi[i], slope_loading=u[i]))
            report = dict(n=count, output=key, observed=float(u@np.log(p/cpi)),
                          adversarial_rate=k, adversarial_slope=negative,
                          mean_example=float(u@np.log((p-35*1.13*mid*avg[:count])/cpi)))
            for d in PLAN['variable_fraction']:
                lower, smallest_grid = envelope(u, p, cpi, v, low, high, d, PLAN['segments'])
                coarse, _ = envelope(u, p, cpi, v, low, high, d, PLAN['segments']//2)
                require(coarse <= lower+1.e-10 and lower <= smallest_grid+1.e-10, 'Nested bounds')
                report[f'minimum_bound_{int(d*100)}'] = lower
                bounds.append(dict(n=count, output=key, fraction=d, lower=lower, coarse=coarse,
                                   sampled_corner_min=smallest_grid))
            slopes.append(report)
    summary = dict(raw_2023=prices, trial=unit, output=mix, fees=fees, early=rh,
                   coverage=test, results=slopes, lag_checks=lag_checks)
    return summary, {'years.csv': years, 'toll.csv': fees, 'lines.csv': lines,
                     'monthly_sales.csv': sales, 'purchase.csv': spend, 'limits.csv': bounds,
                     'adverse.csv': witness_rows, 'slopes.csv': slopes, 'lags.csv': lag_checks}


def validate(r):
    check_hashes(r, FILES)
    require(r['design'] == PLAN, 'Plan')
    m = r['summary']
    src = read(CAT)['sources']
    require(sum(x['used'] for x in src.values()) == 8 and all(
        x['pdf_pages'] and len(x['sha256']) == 64 for x in src.values() if x['used']), 'Sources')
    require(m['raw_2023'] == [5224, 2798, 2300] and m['trial']['unallocated_2023_t'] == 193,
            'Production calendar')
    require(m['coverage']['common_profiles'] == 150 and m['coverage']['possible_profiles'] == 124
            and m['coverage']['quote_days'] == [59, 64, 60], 'Timing coverage')
    require(len(m['results']) == 6 and all(x['minimum_bound_10'] > 0 for x in m['results']),
            'Positive stable timing bounds')
    require(all(x['adversarial_slope'] < 0 for x in m['results'] if x['n'] == 33),
            'Adversarial witness')
    require(len(m['lag_checks']) == 24 and min(x['low'] for x in m['lag_checks']) > 0,
            'Linear release lags')
    require(abs(m['fees'][1]['gm_recomputed']-m['fees'][1]['gm_reported']) > 4,
            'Retain the unresolved fee margin')
    return m


def run(base, src, out):
    sig = fingerprints(FILES)
    summary, tables = compute(base, src)
    r = dict(design=PLAN, sha256_lf=sig, summary=summary)
    validate(r)
    return finish(private_directory(out), r, tables)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'src', 'out'):
        parser.add_argument('--'+name, type=Path)
    args = parser.parse_args()
    require(bool(args.base) == bool(args.src) == bool(args.out), 'Supply all paths or none')
    r = run(args.base, args.src, args.out) if args.base else read(OUT)
    print(validate(r)['results'][4])
