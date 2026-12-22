"""Section 131. Event calendars, product-level checks and conditional activity bounds.

Only floors of the cross-specification minima from section 128 leave the private
archive. A reported plan is never used as a realized interruption in the sample.
"""
import argparse
import calendar
import math
from datetime import date, timedelta
from pathlib import Path

from . import mixed_incentive as mi, plant_actuals_sources as src
from .record import (VERIFY, check_hashes, close, fingerprints, finish, months, private_directory,
                     read, require, rows, write_json)

OUT = VERIFY / 'lc_evidence_plant_actuals_20261223.json'
FILES = [*mi.FILES, mi.OUT, Path(src.__file__).resolve(), Path(__file__).resolve()]
PLAN = dict(periods=months('2025-07', '2025-09'), cases=mi.PLAN['names'], scale=45000,
            start='2025-07-25', plan_days=26, actual_days=None, rounding_t=.005,
            monthly_line_output_available=False, direction='toward_spodumene',
            scope='Lagged mix, unconstrained reassignment cost, cross-case minimum floored '
                  'separately each month. Treat all four lines as convertible in the comparison. '
                  'Firm-wide production, product capacity and transferable activity differ.')
EPS = PLAN['rounding_t']


def transcribed(key, page, *strings):
    """Tie each transcription to the exact strings checked on the numbered page."""
    text = src.REGISTRY[key]['anchors'][str(page)]
    require(all(any(s in row for row in text) for s in strings), f'{key} {page} transcription')


def jiangte():
    transcribed('jiIR', 1, '4.5万吨/年', '两条锂辉石/锂云母混线')
    transcribed('jp', 1, '2025年7月25日', '26天左右', '全部锂盐生产线')
    transcribed('jr', 1, '于前期停产', '将于近日正式复工复产')
    transcribed('jiY', 22, '15,485.23', '15,778.23', '522.05', '815.05')
    transcribed('jy', 21, '13,610.0315,485.23', '13,764.0815,778.23', '368.00522.05')
    q24, q25 = 15485.23, 13610.03
    reports = {'2024': [815.05, q24, 15778.23, 522.05], '2025': [522.05, q25, 13764.08, 368.]}
    for inv, qty, sales, end in reports.values():
        close(inv + qty - sales, end)
    # A uniform calendar-day benchmark, not reconstructed stoppage days.
    days = lambda old, new: 365 - 366 * new / old
    needed = [days(q24 - EPS, q25 + EPS), days(q24 + EPS, q25 - EPS)]
    require(needed[0] > PLAN['plan_days'], 'Calendar benchmark')
    return dict(scope='锂矿采选及锂盐制造业', fields=['opening', 'production', 'sales', 'closing'],
                annual_t=reports, equivalent_days=days(q24, q25), equivalent_interval=needed,
                relative_daily_if_plan=q25 / (365 - PLAN['plan_days']) / (q24 / 366),
                confirmed_stop=True, restart_date=None, mine_permit_is_output=False)


def gap(jul, aug, down, annual):
    """Minimum outside capacity-day equivalents in two 31-day months.

    One plant has 62-down available days, at most 31 in each month. For fixed
    split, add only positive shortfalls. The displayed maximum is the lower
    envelope over continuous splits. Check it against *all* allowable integer
    shutdown positions (a contiguous interruption suffices for any split).
    """
    require(all(math.isfinite(x) and x >= 0 for x in (jul, aug, annual))
            and isinstance(down, int) and 0 <= down <= 62, 'Calendar inputs')
    rate = annual / 365
    lo = max(0, jul - 31 * rate, aug - 31 * rate, jul + aug - (62 - down) * rate)
    def fixed(h):
        require(0 <= h <= 31 and 0 <= down - h <= 31, 'Outage split')
        return max(0, jul - (31 - h) * rate) + max(0, aug - (31 - down + h) * rate)
    count = range(max(0, down - 31), min(31, down) + 1)
    integer = min(fixed(h) for h in count)
    require(lo - 1e-8 <= integer <= lo + rate + 1e-8, 'Integer allocation')
    return lo, integer, fixed


def calendar_check(bounds):
    """All numbers are *capacity equivalents*, with no stock carried across months."""
    require(list(bounds) == PLAN['periods'] and all(type(x) is int and x > 0 for x in bounds.values()),
            'Monthly lower envelope')
    start = date.fromisoformat(PLAN['start'])
    h = PLAN['plan_days']
    end = start + timedelta(days=h)
    split = [(date(2025, 8, 1) - start).days, (end - date(2025, 8, 1)).days]
    ndays = [calendar.monthrange(2025, m)[1] for m in (7, 8, 9)]
    j, a, s = (x * n / 365 for x, n in zip(bounds.values(), ndays))
    cap = PLAN['scale']
    no_stop = gap(j, a, 0, cap)[0]
    relaxed, integer, fixed = gap(j, a, h, cap)
    as_announced = fixed(split[0])
    require(0 < no_stop <= relaxed <= integer <= as_announced, 'Calendar ordering')
    # Minimum design scale if this one plant alone were to cover July and August.
    need = max(j / 31, a / 31, (j + a) / (62 - h)) * 365
    close(gap(j, a, h, need)[0], 0.)
    sep = max(0., s - cap * ndays[2] / 365)
    return dict(annual_lower_t=bounds, monthly_lower_t=[j, a, s], hypothetical_split=split,
                outside_jul_aug_t=dict(no_outage=no_stop, anywhere_26=relaxed,
                                       whole_days_26=integer, planned_split=as_announced),
                required_single_annual_t_26=need, outside_sep_t_no_outage=sep)


def product_calendar():
    """Yongshan: one shared unit changes *product*, not feed. Half-open intervals."""
    windows = [('2025', '2025-01-01', '2025-06-17', '2025-08-01', '2026-01-01', 'OH', 'LC'),
               ('2026H1', '2026-01-01', '2026-03-08', '2026-04-16', '2026-07-01', 'LC', 'OH')]
    data = {'2025': {'LC': (20344.52, 13814.27, 67.90), 'OH': (21863.01, 14463.09, 66.15)},
            '2026H1': {'LC': (9805.48, 7948.12, 81.06), 'OH': (10623.29, 9385.31, 88.35)}}
    transcribed('y1', 98, '30,000吨电池级氢氧化锂', '15,000吨电池级碳酸锂', '灵活转换')
    for key, page in [('y1', 99), ('y7', 65)]:
        transcribed(key, page, '2025年6月17日', '8月1日', '2026年3月8日', '2026年4月16日')
    annual = {}
    result = {}
    for label, first, switch, resume, stop, old, new in windows:
        d0, t, r, d1 = map(date.fromisoformat, (first, switch, resume, stop))
        working = {old: (t - d0).days, new: (d1 - r).days}
        duration = (r - t).days
        require(min(working.values()) > 0 and duration > 0 and
                sum(working.values()) + duration == (d1 - d0).days, 'Switch calendar')
        dedicated = 15000 if label == '2025' else 7500
        result[label] = rec = dict(from_product=old, to_product=new, switch=switch,
                                   resume=resume, elapsed_days=duration, dedicated_t_each=dedicated)
        for product, (cap, qty, pct) in data[label].items():
            terms = f'{cap:,.2f}{qty:,.2f}{pct:.2f}%'
            for key, page in [('y1', 98), ('y7', 65)]:
                transcribed(key, page, terms)
            if label == '2025':
                for key, page in [('y0', 89), ('ya', 60)]:
                    transcribed(key, page, terms)
            require(abs(qty / cap * 100 - pct) <= EPS, 'Printed use rate')
            days = working[product]
            low = (cap - dedicated - EPS) * 365 / days
            high = (cap - dedicated + EPS) * 365 / days
            if label == '2025':
                # Infer the sole whole-tonne annual rate consistent with FY25.
                require(math.ceil(low) == math.floor(high), 'No unique integer annual rate')
                annual[product] = math.ceil(low)
            rate = annual[product]  # Never update on 2026.
            require(low <= rate <= high, 'Second window calendar mismatch')
            predicted = dedicated + rate * days / 365
            close(predicted, cap, EPS)
            lower = max(0., qty - EPS - dedicated)
            upper = min(qty + EPS, cap + EPS - dedicated)
            require(0 <= lower <= upper, 'Conditional switched production bounds')
            rec[product] = dict(reported_capacity_t=cap, output_t=qty, use_pct=pct, days=days,
                                calendar_capacity_t=predicted, implied_annual_interval=[low, high],
                                conditional_switched_output_t=[lower, upper],
                                dedicated_overrun_to_erase_lower=lower / dedicated,
                                daily_prorated_base_error_t=15000 * (d1 - d0).days / 365 - dedicated)
        rec['extra_capacity_if_instant_t'] = duration * annual[new] / 365
    return dict(rate_from_2025_t_per_year=annual, windows=result)


def brine():
    """Zabuye: compare co-products separately; the 2025 windows are denominators only."""
    transcribed('z1', 11, '1.2万吨', '15.6万吨')
    transcribed('z1', 13, '10,934.61', '13,346.00', '2,602.30', '728.80', '2025年10月投产')
    transcribed('z1', 14, '2,411.39', '524.80', '656.51', '131.71')
    transcribed('z1', 151, '7-9月', '9月30日', '合格产品产量')
    transcribed('z2', 10, '未有锂精矿产品产出', '2,987.30', '2,263.70', '2,106.22',
                '32,665.00', '35,189.91', '上年同期尚未开展')
    ledger = {'LC': [12000, 656.51, 524.80, 131.71, 2263.70, 2106.22],
              'KCl': [156000, 13346., 10934.61, 2411.39, 32665., 35189.91]}
    results = {}
    for product, (rate, q, s, end, prod, sold) in ledger.items():
        close(q - s, end)
        implied = end + prod - sold
        results[product] = dict(annual_design_t=rate, production_sales_end_2025_t=[q, s, end],
                                production_sales_2026H1_t=[prod, sold],
                                implied_end_t=implied, net_unexplained_min_t=max(0., -implied - 3 * EPS),
                                annual_rate_fraction_2025=[q * 365 / rate / d for d in (184, 92)],
                                annual_rate_fraction_2026H1=prod * 365 / rate / 181)
    lc, k = ledger['LC'], ledger['KCl']
    ratio = [k[t] / lc[t] for t in (0, 1, 4)]
    a = (k[1] - EPS) / (lc[1] + EPS)
    b = (k[4] + EPS) / (lc[4] - EPS)
    require(a > b and results['KCl']['net_unexplained_min_t'] > 0, 'Net flow and co-product test')
    # min_c max_t |c * LC_t / KCl_t - 1| over independent display intervals.
    return dict(products=results, concentrate_open_t=[2602.30, 728.80], concentrate_sales_t=2987.30,
                concentrate_implied_t=2602.30 + 728.80 - 2987.30,
                kcl_per_lc_design_2025_2026H1=ratio, min_relative_fixed_ratio_error=(a - b) / (a + b))

def extract(data, ref):
    """Recheck the complete direction file against the public reference before taking the minima."""
    records = {(r['name'], r['month']): r for r in data}
    require(len(records) == len(data) == sum(x['uncovered'] for x in ref['cases'].values()),
            'Unique direction records')
    dates = months(mi.PLAN['first'], mi.PLAN['last'])
    for key, stats in ref['cases'].items():
        group = [r for r in data if r['name'] == key]
        require(len(group) == stats['uncovered'] and all(r['month'] in dates and
                dates.index(r['month']) + 1 == int(r['index']) for r in group), 'Coverage')
        values = sorted(float(r['lower']) for r in group)
        require(all(math.isfinite(v) and v >= 0 for v in values), 'Capacity')
        close(values[-1], stats['highest'])
        close(values[-2], stats['second'])
        for sign, field in ((1, 'toward_mica'), (-1, 'toward_sc'), (0, 'ambiguous')):
            require(sum(int(r['signed']) == sign for r in group) == stats[field], 'Direction counts')
    output = {}
    for t in PLAN['periods']:
        batch = [records.get((key, t)) for key in PLAN['cases']]
        require(all(r and int(r['signed']) == -1 and r['positive'] == '' and r['negative']
                    and float(r['check']) <= mi.PLAN['guard'] for r in batch), 'Target direction')
        output[t] = math.floor(min(float(r['lower']) for r in batch))
    return output


def summary(bounds):
    return dict(plan=PLAN, disclosures=src.index(), jiangte=jiangte(), calendar=calendar_check(bounds),
                yongshan=product_calendar(), zabuye=brine())


def validate(v):
    check_hashes(v, FILES)
    ref = mi.validate(read(mi.OUT))
    require(len(PLAN['cases']) == 6 and mi.PLAN['scale'] == PLAN['scale'] and
            v['directions_sha256'] == ref['local_sha256']['directions.csv'], 'Inputs')
    rec = v['summary']
    bounds = rec['calendar']['annual_lower_t']
    require(rec == summary(bounds), 'Published arithmetic')
    require(bounds == {'2025-07': 21886, '2025-08': 102020, '2025-09': 132401},
            'Cross-specification lower envelope')
    require(set(v['local_sha256']) == {'pages.csv', 'calendar.csv'}
            and all(len(bytes.fromhex(x)) == 32 for x in v['local_sha256'].values()), 'Local receipts')
    return v


def run(root, out, raw=None, source=None):
    private_directory(out)
    pages = src.verify(root, raw)
    ref = mi.validate(read(mi.OUT))
    sha = ref['local_sha256']['directions.csv']
    data = rows((source or root / '转产A') / 'directions.csv', sha)
    bounds = extract(data, ref)
    rec = summary(bounds)
    j, a, _ = rec['calendar']['monthly_lower_t']
    table = []
    for h in range(63):
        d, integer, _ = gap(j, a, h, PLAN['scale'])
        table.append(dict(hypothetical_days=h, continuous_min_t=d, integer_min_t=integer))
    result = dict(sha256_lf=fingerprints(FILES), directions_sha256=sha, summary=rec)
    return validate(finish(out, result, {'pages.csv': pages, 'calendar.csv': table}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for arg in ['root', 'out', 'raw', 'source']:
        p.add_argument('--' + arg, type=Path)
    p.add_argument('--publish', action='store_true')
    args = p.parse_args()
    if args.root is None:
        require(not (args.out or args.source or args.raw or args.publish), 'Private inputs')
        validate(read(OUT))
    else:
        require(args.out is not None, 'Fresh private output')
        report = run(args.root, args.out, args.raw, args.source)
        if args.publish:
            write_json(OUT, report)
