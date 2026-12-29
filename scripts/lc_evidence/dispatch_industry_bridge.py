"""#822. Dated price and output observation bridges without a model score."""

from collections import defaultdict
from datetime import date, timedelta
from math import fsum, isclose, isfinite, log, log1p
from pathlib import Path

from . import (dispatch_forecast_inputs as forecast, dispatch_industry_archive as archive,
               dispatch_plan_vintages as steel, dispatch_quote_pairs as quote, emp_routes as routes)
from .record import ROOT, digest, mapped, months, read, require, rows
from scripts import verify_core_workbooks as workbooks

REG = ROOT / 'references/lc_evidence_dispatch_industry_bridge_20261229.json'
FILES = list(dict.fromkeys([
    REG, *archive.FILES, *forecast.FILES, *steel.FILES, *quote.FILES, *routes.FILES, routes.OUT,
    Path(workbooks.__file__).resolve(), Path(__file__).resolve(),
    ROOT / 'tests/test_lc_dispatch_industry_bridge.py',
]))
DAYS = tuple(d for d in months('2024-08', '2025-09') if d != '2025-04')
EPS = 1.e-12
COMPARE = {
    'same_day_dongwu_to_smm_workbook': ('dongwu_day10', 'smm_day10'),
    'same_workbook_day10_to_month_mean': ('smm_day10', 'smm_month'),
    'dongwu_day10_to_smm_month_joint': ('dongwu_day10', 'smm_month'),
    'same_day_dongwu_to_wind': ('dongwu_day10', 'wind_day10'),
    'steel_to_smm_workbook_total_joint': ('steel_total', 'smm_total'),
    'smm_workbook_total_to_three_routes': ('smm_total', 'smm_primary'),
    'smm_published_first_change_to_workbook_total_joint': ('smm_first', 'smm_total'),
    'steel_published_growth_to_adjacent_levels': ('steel_published', 'steel_total'),
    'steel_expansion_to_printed_old_sample': ('steel_total', 'steel_old_sample'),
    'tonghui_same_report_three_to_four': ('tonghui_primary', 'tonghui_all_four'),
}


def _previous(day):
    return (date.fromisoformat(day + '-01') - timedelta(days=1)).isoformat()[:7]


def _same(a, b):
    return isclose(a, b, rel_tol=0., abs_tol=EPS)


def _growth(previous, current, inflation=0.):
    if previous is None or current is None:
        return None
    require(min(previous, current) > 0. and all(isfinite(x) for x in (previous, current, inflation)),
            'Positive observed levels and finite deflator')
    return log(current / previous) - inflation


def _smm_daily():
    meta = read(archive.CORE)['sources']['smm']
    path = Path.home() / 'Desktop/IC-DSGE/data' / meta['file_name']
    book, receipt = workbooks.load_source(path, 'smm')
    try:
        require(receipt == meta, 'Original #17/#322 SMM workbook')
        sheet = book[workbooks.PRICE_SHEET]
        require(sheet['C3'].value == '碳酸锂（99.5%电池级/国产,元/吨）', 'Original SMM quote definition')
        signed_months = set(DAYS) | {_previous(d) for d in DAYS}
        series, grouped = {}, defaultdict(list)
        for _, raw_day, price in sheet.iter_rows(min_row=4, max_col=3, values_only=True):
            parsed = workbooks.observation_date(raw_day)
            if parsed is None or (day := parsed.strftime("%Y-%m-%d"))[:7] not in signed_months:
                continue
            require(day not in series and workbooks.number(price) and price > 0.,
                    'One positive battery-grade quote per source date')
            series[day] = float(price)
            grouped[day[:7]].append(float(price))
        means = {d: fsum(x)/len(x) for d, x in grouped.items()}
        return series, means, {d: len(x) for d, x in grouped.items()}, receipt['sha256']
    finally:
        book.close()


def _tonghui(study, edition):
    certificate = read(routes.OUT)
    table = mapped(rows(study / '真实校准_20261225' / ('工艺' + edition) / 'routes.csv',
                        certificate['local_sha256']['routes.csv']), 'month')
    schedule, provenance = routes.schedule(), routes.metadata()
    source = {}
    used = set(DAYS) | {_previous(d) for d in DAYS}
    for d, row in table.items():
        if d not in used:
            continue
        info = provenance[schedule[d]]
        require(all(row[key] == str(info[key]) for key in
                    ('report', 'report_date', 'q_page', 'total_type', 'source_url', 'sha256')),
                'Both route endpoints retain the published report and page')
        primary = float(row['primary_t'])
        recycle = float(row['recycle_t'])
        require(primary == sum(float(row[key]) for key in ('sc_t', 'mica_t', 'salt_t'))
                and recycle > 0., 'Original Tonghui primary and explicit recycling columns')
        source[d] = dict(report=row['report'], issue=row['report_date'], sha256=row['sha256'],
                         page=int(row['q_page']), primary=primary, recycle=recycle)
    return source, certificate['local_sha256']['routes.csv']


def _same_report(previous, current):
    return (previous is not None and current is not None and
            all(previous[key] == current[key] for key in ('report', 'issue', 'sha256', 'page')))


def _quantity_before_percent(level, half, printed, printed_half):
    require(level > half >= 0. and printed_half >= 0. and printed - printed_half > -100.,
            'Positive level and finite published-rate interval')
    lower = (level - half)/(1. + (printed + printed_half)/100.)
    upper = (level + half)/(1. + (printed - printed_half)/100.)
    return [lower, upper]


def _steel_pair(previous, current, plan, rate):
    steel.pair(previous, current, plan)
    before, b_half = previous['actual']
    now, y_half = current['actual']
    pct, pct_half = float(rate['actual_pct']), float(rate['actual_half_pp'])
    plan_pct = rate['planned_pct'], rate['plan_half_pp']
    require(bool(plan_pct[0]) == bool(plan_pct[1]), 'Published plan rate and half-step share coverage')
    implied = _quantity_before_percent(now, y_half, pct, pct_half)
    current_growth = _growth(before, now)
    percent_compatible = max(implied[0], before-b_half) <= min(implied[1], before+b_half) + 1.e-8
    require(percent_compatible == (rate['level_rate_compatible'] == 'True'), 'Signed Steel realization base flag')
    if plan_pct[0]:
        plan_pct = list(map(float, plan_pct))
        implied_plan = _quantity_before_percent(*previous['next_plan'], *plan_pct)
        plan_compatible = max(implied_plan[0], before-b_half) <= min(implied_plan[1], before+b_half) + 1.e-8
        require(plan_compatible == (rate['plan_rate_compatible'] == 'True'), 'Signed Steel planning base flag')
    else:
        plan_pct = implied_plan = plan_compatible = None
        require(not rate['plan_rate_compatible'], 'Missing printed plan percent has no base flag')
    old = current['old']
    detail = dict(previous_issue=previous['url'], current_issue=current['url'],
                  previous_time=previous['time'], current_time=current['time'],
                  previous=[before,b_half], current=[now,y_half], plan=list(previous['next_plan']),
                  one_publication=(previous['sha256'] == current['sha256']),
                  prior_from_plan_issue=True, target_expanded=old is not None,
                  prior_expanded=previous['old'] is not None,
                  old_sample_target=list(old) if old is not None else None,
                  printed_growth_pct=[pct,pct_half], printed_plan_pct=plan_pct,
                  implicit_previous_from_growth=implied, implicit_previous_from_plan=implied_plan,
                  printed_growth_compatible=percent_compatible, printed_plan_compatible=plan_compatible)
    changes = dict(steel_total=current_growth, steel_published=log1p(pct/100.),
                   steel_old_sample=_growth(before,old[0]) if old is not None else None)
    return detail, changes


def _price_pair(previous, current, a, b, daily, mean_counts, wind):
    before, day = previous['day'], current['day']
    inflation = log(b['cpi']/a['cpi'])
    require(_same(inflation, log(float(current['cpi'])/float(previous['cpi']))),
            'The historical workbook and the original target use one CPI chain')
    q0, q1 = float(previous['spot']), float(current['spot'])
    p0, p1 = daily.get(before), daily.get(day)
    qq0, qq1 = wind
    def basis(price):
        return log(float(current['close'])/price) if price is not None else None

    values = dict(dongwu_day10=_growth(q0,q1,inflation), smm_day10=_growth(p0,p1,inflation),
                  smm_month=_growth(a['p'],b['p'],inflation), wind_day10=_growth(qq0,qq1,inflation))
    detail = dict(previous_date=before, date=day, previous_contract=previous['contract'],
                  contract=current['contract'], futures_close=float(current['close']),
                  deflator=inflation, dongwu=[q0,q1], smm_same_day=[p0,p1],
                  wind_same_day=[qq0,qq1], smm_month=[a['p'],b['p']], smm_daily_counts=mean_counts,
                  b_dongwu=basis(q1), b_smm_same_day=basis(p1), b_wind=basis(qq1))
    return detail, values


def _counts(monthly):
    def sign(x):
        return int(x > EPS) - int(x < -EPS)

    result = {}
    for name, (old,new) in COMPARE.items():
        pair = [(r['changes'][old],r['changes'][new]) for r in monthly.values()]
        usable = [(a,b) for a,b in pair if a is not None and b is not None]
        result[name] = dict(paired=len(usable), missing=len(pair)-len(usable),
                            sign_disagreements=sum(sign(a) != sign(b) for a,b in usable),
                            opposite_signs=sum(sign(a)*sign(b) == -1 for a,b in usable))
    return result


def compute(study, lab, edition):
    """Return private monthly rows and public-safe coverage and sign counts."""
    study, lab = Path(study).resolve(), Path(lab).resolve()
    require(edition in ('A','B') and lab.is_dir() and not lab.is_relative_to(ROOT),
            'Authorized study edition and local analysis directory')
    spec = read(REG)
    require(spec['id'] == 822 and edition in spec['versions'] and len(DAYS) == 13
            and DAYS == quote.SMM_DATES == forecast.DAYS[:13], 'Registered overlap and original score gap')
    panel, archive_proof = archive.load(study,edition)
    history = {str(day): {k:float(panel[k][i]) for k in ('p','q','primary','sc','mica','salt','cpi')}
               for i,day in enumerate(panel['month'])}
    core, plans, targets, manifests = forecast._market_rows(study,edition)
    published, scored, articles = steel.load(study)
    require(plans == published and tuple(scored) == forecast.DAYS, 'Same #733 and #750 Steel issues')
    rates = steel.rates(study)
    baseline, alternative, first_change = quote.load(study/'交付与存量_20261226',edition)
    strip = mapped([r for r in quote._signed(study/'实据校核_20261225'/('曲线'+edition)/'strip.csv',
                   quote.CURVE) if r['rank'] == '10'], 'month')
    clock = mapped(quote._signed(study/'生产决策_20261220/产量预期/核算/clock.csv',quote.OUTLOOK), 'month')
    daily, means, n, workbook_sha = _smm_daily()
    require(workbook_sha == archive_proof['sha256']['workbooks']['smm'], 'One vintage for SMM daily and core levels')
    tonghui, routes_sha = _tonghui(study,edition)
    monthly = {}
    for i,d in enumerate(DAYS):
        prev = _previous(d)
        a,b = history[prev],history[d]
        require(all(f'{means[m]:.6f}' == f'{history[m]["p"]:.6f}' for m in (prev,d)),
                'The original daily quote mean reproduces the #322 monthly printed value')
        require(all(_same(r['primary'],fsum(r[k] for k in ('sc','mica','salt'))) for r in (a,b)),
                'Original SMM primary scope, with no allocation of the residual')
        p, prices = _price_pair(core[prev],core[d],a,b,daily,[n[prev],n[d]],
                                [float(strip[m]['wind']) for m in (prev,d)])
        s, steel_growth = _steel_pair(articles[prev],articles[d],plans[d],rates[d])
        truth = targets[d]
        require(_same(prices['dongwu_day10'], baseline[i,0])
                and _same(prices['dongwu_day10'],float(truth['dp']))
                and _same(prices['wind_day10'],alternative[i,0])
                and _same(p['b_dongwu'],float(truth['basis'])) and _same(p['b_wind'],alternative[i,3])
                and _same(steel_growth['steel_total'],baseline[i,1])
                and _same(steel_growth['steel_total'],float(truth['dq_steel_printed']))
                and _same(_growth(s['previous'][0],s['plan'][0]),float(truth['plan_log'])),
                'Exact original #733 target and same-date #657 quote replacement')
        h0,h1 = tonghui.get(prev),tonghui.get(d)
        th_pair = _same_report(h0,h1)
        if th_pair:
            th3 = _growth(h0['primary'],h1['primary'])
            th4 = _growth(h0['primary']+h0['recycle'],h1['primary']+h1['recycle'])
        else:
            th3 = th4 = None
        smm = dict(previous=a,current=b,workbook_same_vintage=True,
                   first_report=[{k:clock[m][k] for k in ('release','actual_url','actual_sha256')}
                                 for m in (prev,d)],
                   printed_change=list(first_change[d]), first_report_prior_level=None)
        changes = dict(**prices,**steel_growth,smm_total=_growth(a['q'],b['q']),
                       smm_primary=_growth(a['primary'],b['primary']),smm_first=first_change[d][0],
                       tonghui_primary=th3,tonghui_all_four=th4)
        gaps = {}
        for name, (old,new) in COMPARE.items():
            u,v = changes[old],changes[new]
            gaps[name] = v-u if u is not None and v is not None else None
        if th_pair:
            ratio_change = _growth(1.+h0['recycle']/h0['primary'], 1.+h1['recycle']/h1['primary'])
            require(_same(gaps['tonghui_same_report_three_to_four'],ratio_change),
                    'Explicit recycling bridge identity within the same report')
        if prices['smm_day10'] is not None:
            require(_same(gaps['same_day_dongwu_to_smm_workbook']+gaps['same_workbook_day10_to_month_mean'],
                          gaps['dongwu_day10_to_smm_month_joint']), 'Additive fixed-sample price bridge')
        monthly[d] = dict(previous=prev,price=p,steel=s,smm=smm,
                          tonghui=dict(previous=h0,current=h1,same_report=th_pair),changes=changes,gaps=gaps)
    require([d for d,r in monthly.items() if r['steel']['target_expanded']] == ['2024-11','2025-02']
            and monthly['2025-05']['steel']['current'][1] == 5000.
            and monthly['2025-05']['steel']['printed_plan_compatible'] is False, 'Original printing and expansion flags')
    proof = dict(archive=archive_proof['sha256']['core_lf'], smm_workbook=workbook_sha,
                 supplemental=manifests, routes=routes_sha,
                 steel_vintages=digest(steel.PUBLIC,True), paired_price=digest(quote.CURVE,True),
                 smm_first_reports=digest(quote.OUTLOOK,True))
    coverage = dict(months=len(monthly), steel_prior_linked=sum(r['steel']['prior_from_plan_issue'] for r in monthly.values()),
                    steel_same_issue=sum(r['steel']['one_publication'] for r in monthly.values()),
                    steel_target_expanded=sum(r['steel']['target_expanded'] for r in monthly.values()),
                    steel_previous_expanded=sum(r['steel']['prior_expanded'] for r in monthly.values()),
                    steel_growth_base_incompatible=sum(not r['steel']['printed_growth_compatible'] for r in monthly.values()),
                    steel_plan_base_incompatible=sum(r['steel']['printed_plan_compatible'] is False for r in monthly.values()),
                    steel_plan_growth_missing=sum(r['steel']['printed_plan_compatible'] is None for r in monthly.values()),
                    tonghui_same_report=sum(r['tonghui']['same_report'] for r in monthly.values()))
    return dict(monthly=monthly, sources=proof), dict(id=822, coverage=coverage, comparisons=_counts(monthly), sources=proof)
