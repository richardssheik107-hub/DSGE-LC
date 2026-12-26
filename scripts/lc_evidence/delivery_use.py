"""#498. Compare a factory balance residual with separately reported use."""
import argparse
from collections import Counter
from datetime import date, datetime, timedelta
from decimal import Decimal as D
from itertools import product
import json
from pathlib import Path
import re
import subprocess
import sys

from . import delivery_vintage as vintage
from . import emp_steel_demand as demand
from .record import ROOT, VERIFY, digest, fingerprints, mapped, read, require, rows, write_json

NAME = 'lc_evidence_delivery_use_20261226.json'
DESIGN = ROOT / 'references' / NAME
OUT = VERIFY / NAME
PLAN = VERIFY / 'lc_evidence_live_plan_20261225.json'
MARKET = VERIFY / 'lc_evidence_emp_market_20261225.json'
DESIGN_HASH = '2ac4a22c216bd67a2d13ce14455fb2cfdb7d3ba92ddd1d341dbd554c6b37e9d5'
SPEC = read(DESIGN)
WINDOWS = SPEC['windows']
INPUT = ROOT / SPEC['lfp']['inputs_reference']
TEST = ROOT / 'tests/test_lc_delivery_use.py'
SOURCE_FILES = [DESIGN, Path(__file__), TEST, PLAN, MARKET, INPUT, vintage.OUT, demand.OUT,
                Path(vintage.__file__), Path(demand.__file__)]
Q, I, LFP, USE = '碳酸锂产量与排产', '冶炼厂月库存', demand.LFP, demand.USE
ACTUAL, NEXT_PLAN, TONNES = '调研产量吨', '下月计划吨', '数量吨'
TONNE_HALF = D('0.5')
FACTORS = (1, 4)
GROUPS = dict(historical_strict=WINDOWS['historical_strict'],
              extension_strict=WINDOWS['extension_strict'],
              extension_date_uncertain=WINDOWS['extension_date_uncertain'])


def previous(month):
    return (date.fromisoformat(month + '-01') - timedelta(days=1)).isoformat()[:7]


def index(rows_, key):
    by_key = {tuple(row[field] for field in key): row for row in rows_}
    require(len(by_key) == len(rows_), 'Duplicate survey field')
    return by_key


def source_tables(study, version):
    folder = study / '数据归档_20261226' / ('归档' + version)
    receipt = vintage.verify(folder)
    require(receipt['version'] == SPEC['archive_version'] and receipt['changed_amounts'] == 0,
            'Unexpected vintage or value revision')

    def load(name):
        path = f'10_surveys/{name}.csv'
        return rows(folder / path, receipt['files'][path])

    tables = {table: mapped(load(table), '统计月') for table in (Q, I, LFP, USE)}
    keys = ('数据表', '指标', '统计期')
    records = index([r for r in load('数值长表') if r['数据表'] in tables], keys)
    screened = index([r for r in load('正文筛选表') if r['数据表'] in tables], keys)
    require(all(records[key] == row for key, row in screened.items()), 'Screened source mismatch')
    return tables, records, screened


def bind(tables, records, table, field, month, target=None):
    raw = tables[table][month]
    if field == NEXT_PLAN:
        require(raw['下月'] == target and previous(target) == month, 'Wrong target for prior plan')
    rec = records[table, field, target or month]
    require(rec['单位'] == '吨' and rec['频率'] == '月'
            and D(rec['数值']) == D(raw[field])
            and all(raw[k] == rec[k] for k in ('来源', '发布时点', '证据', '备注'))
            and '正文' in rec['证据'], 'Monthly physical source does not match certified long table')
    return rec


def match_releases(source, publication, value):
    require(D(source['数值']) == D(value) and source['来源'] == publication['source']
            and source['发布时点'] == publication['posted']
            and '正文' in source['证据'], 'Different original figure or date')


def use_amount(papers, record, is_strict):
    archived, paths = papers
    month = record['统计期']
    prior = archived[month]
    page = demand.parse(paths[record['来源']])
    parsed = demand.use(prior, {record['来源']: page})
    match_releases(record, parsed, parsed['use_t'])
    require(parsed['days_after_end'] > 0 and parsed['same_date'] == is_strict,
            'Use publication date and screen differ')
    text = page['full'] or page['summary']
    # Verify the printed last decimal independently of the normalized archive cell.
    values = re.findall(r'中国碳酸锂月度耗用量为([\d,.]+)吨', text)
    require(len(values) == 1, 'Number of published use amounts')
    printed = D(values[0].replace(',', ''))
    require(printed == parsed['use_t'], 'Published use amount differs')
    return printed, TONNE_HALF.scaleb(printed.as_tuple().exponent)


def sources(study, version):
    tables, long, screened = source_tables(study, version)
    output = mapped(rows(study / '实据校核_20261225' / ('排产' + version) / 'issues.csv',
                         read(PLAN)['local_sha256']['issues.csv']), 'target')
    market_stock = mapped(rows(study / '真实校准_20261225' / ('市场' + version) / 'monthly.csv',
                               read(MARKET)['local_sha256']['monthly.csv']), 'month')
    lfp_receipt = read(demand.OUT)['local_sha256']['lfp.csv']
    materials = mapped(rows(study / '真实校准_20261225' / ('钢联需求' + version) / 'lfp.csv',
                            lfp_receipt), 'period')
    original, paths = demand.inventory(study / '钢联补充_20261225')
    use_papers = mapped(original[USE], '统计月'), paths
    expected = set(GROUPS['historical_strict'] + GROUPS['extension_strict'])
    require({t for k, _, t in screened if k == USE} == expected, 'Changed strict use selection')
    fresh = WINDOWS['extension']
    use_months = expected | set(GROUPS['extension_date_uncertain'])
    panel = []
    for t in sorted(use_months | set(fresh)):
        prior = previous(t)
        printed = output[t]
        stock = bind(tables, long, I, TONNES, t)
        opening = bind(tables, long, I, TONNES, prior) if prior in tables[I] else None
        q = bind(tables, long, Q, ACTUAL, t) if t in tables[Q] else None
        require((q is None or opening is None) == (t == '2025-12'),
                'Only the registered historical month uses the signed predecessors')
        for rec in (q, stock, opening):
            if rec is not None:
                require(rec == screened[(rec['数据表'], rec['指标'], rec['统计期'])],
                        'Missing production or stock source from screen')
        if q is not None:
            match_releases(q, dict(source=printed['report_source'], posted=printed['release'][:16]),
                           printed['reported'])
        if t in GROUPS['historical_strict']:
            require(D(market_stock[t]['mysteel']) == D(stock['数值'])
                    and market_stock[t]['stock_url'] == stock['来源'],
                    'Historical stock differs in certified overlap')
        opened, opened_source = ((opening['数值'], opening['来源']) if opening else
                                 (market_stock[prior]['mysteel'], market_stock[prior]['stock_url']))
        require(stock['发布时点'][:7] > t, 'Factory closing stock article before month-end')
        use = None
        if t in use_months:
            use_record = bind(tables, long, USE, TONNES, t)
            use = use_amount(use_papers, use_record, t in expected)
            require(use_record['来源'] not in {printed['report_source'], stock['来源'], opened_source},
                    'Use field must have a separate article')

        def lfp(month, planned=False):
            article = materials[month]
            rec = bind(tables, long, LFP, NEXT_PLAN if planned else ACTUAL,
                       month, article['target'] if planned else None)
            require(rec == screened[(rec['数据表'], rec['指标'], rec['统计期'])],
                    'LFP missing from upgraded screen')
            tag = 'plan' if planned else 'actual'
            value = article['planned_t' if planned else 'reported_t']
            match_releases(rec, article, value)
            if planned:
                target = date.fromisoformat(t + '-01')
                require(date.fromisoformat(article['posted'][:10]) == target - timedelta(days=1),
                        'Plan was not dated before the target month')
            return D(value), D(article[tag + '_half_t'])

        row = dict(month=t, q=(D(printed['reported']), D(printed['actual_half'])),
                   i=(D(stock['数值']), TONNE_HALF), i0=(D(opened), TONNE_HALF), use=use)
        if t in fresh:
            row.update(lfp=lfp(t), plan=lfp(prior, planned=True))
        panel.append(row)
    return panel


def band(measure, factor):
    value, half = measure
    require(value > half * factor > 0, 'Invalid date-specific precision range')
    return value - half * factor, value + half * factor


def subtract(a, b):
    return a[0] - b[1], a[1] - b[0]


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def extreme(values):
    values = tuple(values)
    return min(values), max(values)


def classify(interval):
    low, high = interval
    return 'positive' if low > 0 else 'negative' if high < 0 else 'crosses_zero'


def prefer(x, shift):
    """Exact range of |U-Q| - |U-(Q+shift)| over shared measurement errors."""
    values = []
    for a in set(x):
        near = min(max(a, shift[0]), shift[1])
        values.extend(abs(a) - abs(a - b) for b in {*shift, near})
    return extreme(values)


def prefer_check(x, shift):
    """Enumerate vertices induced by the two kinks on the rectangle."""
    vertices = list(product(x, shift))
    if x[0] <= 0 <= x[1]:
        vertices.extend((D(0), b) for b in shift)
    vertices.extend((a, a) for a in (*x, *shift)
                    if x[0] <= a <= x[1] and shift[0] <= a <= shift[1])
    if x[0] <= 0 <= x[1] and shift[0] <= 0 <= shift[1]:
        vertices.append((D(0), D(0)))
    return extreme(abs(a) - abs(a - b) for a, b in vertices)


def coefficients():
    from decimal import ROUND_CEILING, ROUND_FLOOR

    info = read(INPUT)['lfp']
    values = [dict(zip(info['columns'], row, strict=True)) for row in info['rows']]
    ratios = [D(str(row['lfp_used'])) /
              (D(str(row['lfp_output'])) + D(str(row['lfp_trials']))) for row in values]
    # Widen to the fourth decimal so neither extremal disclosure is excluded.
    return (min(ratios).quantize(D('.0001'), rounding=ROUND_FLOOR),
            max(ratios).quantize(D('.0001'), rounding=ROUND_CEILING))


def calculate(panel, factor, verify=False):
    by_month = mapped(panel, 'month')
    low, high = coefficients()
    result = {}
    for t, row in by_month.items():
        q = band(row['q'], factor)
        old, current = band(row['i0'], factor), band(row['i'], factor)
        shift = subtract(old, current)
        y = add(q, shift)
        if verify:
            y = extreme(a + b - c for a, b, c in product(q, old, current))
        s = dict(q=q, exit=y)
        if row['use']:
            u = band(row['use'], factor)
            s.update(use=u, bridge=subtract(u, y), output_gap=subtract(u, q),
                     improvement=(prefer_check if verify else prefer)(subtract(u, q), shift))
            if verify:
                s['bridge'] = extreme(a - b - c + d for a, b, c, d in product(u, q, old, current))
            if previous(t) in result and 'use' in result[previous(t)]:
                prior = result[previous(t)]
                s['changes'] = {k: subtract(s[k], prior[k]) for k in ('q', 'exit', 'use')}
        if 'lfp' in row:
            actual, plan = band(row['lfp'], factor), band(row['plan'], factor)
            s['lfp_surprise'] = subtract(actual, plan)
            s['material'] = {}
            for label, report in [('same_month', row), ('next_month', by_month.get(next_month(t)))]:
                if report is None or 'lfp' not in report:
                    continue
                observed = band(report['lfp'], factor)
                demand_band = observed[0] * low, observed[1] * high
                s['material'][label] = {k: subtract(demand_band, s[k])
                                        for k in ('q', 'exit', 'use') if k in s}
        result[t] = s
    return result


def next_month(t):
    month = date.fromisoformat(t + '-01')
    return (month.replace(day=28) + timedelta(days=4)).isoformat()[:7]


def report(results):
    summary = {}
    for factor, tape in results.items():
        use = {}
        for label, dates in GROUPS.items():
            use[label] = {key: dict(Counter(classify(tape[t][key]) for t in dates))
                          for key in ('bridge', 'output_gap', 'improvement')}

        def changes(dates):
            valid = [t for t in dates if previous(t) in dates and 'changes' in tape[t]]
            return dict(pairs=len(valid), same_direction={
                k: sum(classify(tape[t]['changes'][k]) ==
                       classify(tape[t]['changes']['use']) != 'crosses_zero' for t in valid)
                for k in ('q', 'exit')})

        material = [tape[t] for t in WINDOWS['extension']]
        summary[factor] = dict(
            reported_use=use,
            historical_changes=changes(GROUPS['historical_strict']),
            sensitivity_changes=changes(GROUPS['extension_date_uncertain'] + GROUPS['extension_strict']),
            lfp_surprise=dict(Counter(classify(r['lfp_surprise']) for r in material)),
            lfp_lower_bound={
                mode: {measure: dict(
                    observations=len(sample),
                    shortfall=sum(classify(interval) == 'positive' for interval in sample))
                    for measure in ('q', 'exit')
                    for sample in [[r['material'][mode][measure] for r in material
                                    if mode in r['material']]]}
                for mode in ('same_month', 'next_month')})
    return summary


def local_run(study, case):
    require(digest(DESIGN, True) == DESIGN_HASH, 'Preregistered design changed')
    source = sources(study, case)
    result = {factor: calculate(source, factor, verify=case == 'B') for factor in FACTORS}
    return dict(private={str(factor): series for factor, series in result.items()},
                summary={str(factor): summary for factor, summary in report(result).items()})


def replay(study):
    # Each process reads its own archive and exits before the other replay starts.
    code = ('import json, sys; from pathlib import Path; '
            'from scripts.lc_evidence.delivery_use import local_run; '
            'print(json.dumps(local_run(Path(sys.argv[1]), sys.argv[2]), '
            'default=lambda x: str(x.normalize()), sort_keys=True))')
    replays = []
    for version in ('A', 'B'):
        process = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-W', 'error', '-c',
                                  code, str(study), version], check=False,
                                 capture_output=True, text=True, encoding='utf8')
        if process.returncode:
            # Traceback line locations aid diagnosis without printing arguments or quantities.
            traceback = [line for line in process.stderr.splitlines() if line.lstrip().startswith('File ')]
            raise ValueError(f'Licensed replay {version} failed\n' + '\n'.join(traceback))
        replays.append(json.loads(process.stdout, parse_float=D))
    require(replays[0] == replays[1], 'Exact private intervals or classifications differ')
    return dict(id=SPEC['id'], version=SPEC['version'], archive=SPEC['archive_version'],
                sha256_lf=fingerprints(SOURCE_FILES), independent_replays=2,
                private_intervals_equal=True, observations=dict(extension=5, historical_strict=3,
                    extension_strict=1, extension_date_uncertain=2, extension_use_missing=2),
                placed_at_previous_month_for_lfp_schedule=True, contemporaneous_trade_inputs=0,
                classifications=replays[0]['summary'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--write', action='store_true', help='Create the coarse public receipt once')
    args = parser.parse_args()
    result = replay(args.study)
    if args.write:
        write_json(OUT, result)
    else:
        require(result == read(OUT), 'Public receipt differs')
    print(json.dumps(result['classifications'], ensure_ascii=False))


if __name__ == '__main__':
    main()

