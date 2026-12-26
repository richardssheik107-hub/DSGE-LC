"""#506. Conditional September inventory closure at a non-month-end opening."""
import argparse
from datetime import date, timedelta
from decimal import Decimal as D
from itertools import product
from pathlib import Path
import re

from . import delivery_trade as trade
from . import delivery_use as use
from .record import ROOT, VERIFY, digest, fingerprints, mapped, read, require, rows, write_csv, write_json

NAME = 'lc_evidence_delivery_offsite_20261226.json'
DESIGN = ROOT / 'references' / NAME
OUT = VERIFY / NAME
TEST = ROOT / 'tests/test_lc_delivery_offsite.py'
PLAN_HASH = '21d6adb1ec092211982b4e1fe4d8ba3c49a42ba66511787974e4ce47ffb0a7ee'
PLAN = read(DESIGN)
FILES = [Path(__file__), TEST, DESIGN, trade.DESIGN, trade.OUT, use.OUT]
SECTORS = ('refinery', 'trader', 'material_terminal')
FIELDS = ('total', *SECTORS)
START, END = '2026-08-26', '2026-09-30'
CALENDAR_START = '2026-08-31'
SOURCE_DATES = [r['date'] for r in PLAN['sources']]
CASES = {(factor, both) for factor, both in product(use.FACTORS, (False, True))}


def only(values):
    value_set = set(values)
    require(len(value_set) == 1, 'Ambiguous observation field')
    return value_set.pop()


def whole(text):
    require(re.fullmatch(r'[\d,]+', text), 'Wrong printed physical-tonne field')
    return int(text.replace(',', ''))


def days(a, b):
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def read_sep_table(page):
    require('2026年9月30日，207家样本' in page.text_content(), 'Wrong September label or headline sample')
    labels = dict(冶炼厂='refinery', 贸易商='trader', 材料厂及终端='material_terminal', 总库存='total')
    levels = {}
    for tr in page.xpath('//tr'):
        cells = [''.join(cell.text_content().split()).replace('\u200b', '') for cell in tr.xpath('./td')]
        if len(cells) >= 2 and cells[0] in labels and re.fullmatch(r'[\d,]+', cells[1]):
            field = labels[cells[0]]
            require(field not in levels, 'Duplicate September inventory cell')
            levels[field] = whole(cells[1])
    return levels, {}, {}


def read_week(page, d):
    suffix = f'{int(d[5:7])}月{int(d[-2:])}日'
    pattern = '库存方面截止' + suffix if d == '2026-08-05' else '截止' + suffix
    text = only(''.join(p.text_content().split()) for p in page.xpath('//p') if pattern in p.text_content())
    if d == '2026-08-05':
        labels = dict(total=r'207家样本内碳酸锂库存', refinery=r'冶炼厂库存',
                      trader=r'贸易商库存（含代持货物）', material_terminal=r'材料厂及终端库存')
    else:
        labels = dict(total=r'207家样本碳酸锂总库存为', refinery=r'(\d+)家样本锂盐厂碳酸锂库存为',
                      trader=r'(\d+)家样本贸易商（含代持(?:下游)?货物）(?:碳酸锂)?库存为',
                      material_terminal=r'(\d+)家样本下游碳酸锂库存(?:为)?')
    levels, movements, counts = {}, {}, {}
    for key, label in labels.items():
        values = only(re.findall(label+r'([\d,]+)吨[，,](?:较前一周|环比上周)(增加|下降|减少)([\d,]+)吨', text))
        if len(values) == 4:
            count, *values = values
            counts[key] = int(count)
        value, sign, change = values
        levels[key] = whole(value)
        movements[key] = whole(change) * (1 if sign == '增加' else -1)
    return levels, movements, counts


def area(study):
    base = (study / '交付与存量_20261226').resolve(strict=True)
    target = base / '厂外核对506'
    require(target.resolve().parent == base, 'Private archive moved outside authorized folder')
    return target


def raw_source(target, receipts, spec):
    key = spec['key']
    receipt = receipts[key]
    path = target / 'raw' / (key + '.html')
    require(receipt['url'] == spec['url'] and receipt['file'] == 'raw/' + path.name
            and receipt['method'] == 'GET' and receipt['request_parameters'] == {}
            and receipt['http_status'] == 200 and digest(path) == receipt['sha256'],
            'Private article receipt differs: ' + key)
    return path


def archive_panel(study):
    from lxml import html

    target = area(study)
    primary = read(target / 'source_receipt.json')['source_snapshots']
    extra = read(target / 'additional_source_receipt.json')
    endpoints = read(target / 'endpoint_check.json')
    receipts = primary | extra
    obs = mapped(rows(target / 'public_report_observations_private.csv',
                      endpoints['private_table_sha256']), 'observation_date')
    methods = [raw_source(target, receipts, spec) for spec in PLAN['methods']]
    methods_text = [''.join(html.fromstring(p.read_bytes()).text_content().split()) for p in methods]
    require('贸易商（61家样本，含代持货物）' in methods_text[0]
            and '贸易商61家' in methods_text[1], 'Published method count differs')
    panel = {}
    for spec in PLAN['sources']:
        d = spec['date']
        page = html.fromstring(raw_source(target, receipts, spec).read_bytes())
        fields, changes, counts = read_sep_table(page) if d == END else read_week(page, d)
        require(set(fields) == set(FIELDS) and sum(fields[k] for k in SECTORS) == fields['total'],
                'Reported stock levels do not add up')
        require(not changes or sum(changes[k] for k in SECTORS) == changes['total'],
                'Reported weekly changes do not add up')
        stored = obs[d]
        require(fields['total'] == int(stored['total_t']) and fields['refinery'] == int(stored['refinery_t'])
                and fields['trader'] == int(stored['trader_t'])
                and fields['material_terminal'] == int(stored['materials_terminal_t'])
                and fields['trader'] + fields['material_terminal'] == int(stored['outside_t'])
                and spec['publication'] == stored['publication_date'], 'Private observation replay differs')
        panel[d] = dict(fields=fields, changes=changes, counts=counts)
    require(list(panel) == SOURCE_DATES, 'Unexpected sample dates')
    return panel


def previous_week(date_, item):
    require(set(item['changes']) == set(FIELDS), 'No source week-on-week change')
    prior = (date.fromisoformat(date_) - timedelta(days=7)).isoformat()
    implied = {k: item['fields'][k] - item['changes'][k] for k in FIELDS}
    require(min(implied.values()) >= 0 and sum(implied[k] for k in SECTORS) == implied['total'],
            'Previous-week arithmetic inconsistent')
    return prior, implied


def outside_band(item, factor):
    stocks = item['fields']
    level = stocks['trader'] + stocks['material_terminal']
    # Two integer-tonne display fields, each with a half-tonne half-width.
    return D(level) - D(factor), D(level) + D(factor)


def stub_requirement(remainder, decrease, verify=False):
    required = use.subtract(remainder, decrease)
    if verify:
        require(required == use.extreme(r - p for r, p in product(remainder, decrease)),
                'Breakpoint cross-check differs')
    return required


def september_trade_rows(study):
    root = trade.location(study)
    checked = read(root / 'calculation_receipt.json')
    is_replay = checked['offline_replay'] == 'PASS'
    for name, sha in checked['sha256'].items():
        require(name in ('source_receipt.json','monthly_trade_private.csv','bridge_sensitivity_private.csv')
                and digest(root / name) == sha, 'Private trade receipt changed')
    raw = rows(root / 'bridge_sensitivity_private.csv', checked['sha256']['bridge_sensitivity_private.csv'])
    found = {(int(r['precision']), r['both_publishers'] == 'True'):
              (D(r['remainder_low_t']), D(r['remainder_high_t']))
              for r in raw if r['month'] == '2026-09' and r['group'] == 'extension_strict_use'}
    require(is_replay and set(found) == CASES and
            sum(r['month'] == '2026-09' for r in raw) == len(CASES), 'Missing or duplicate September trade case')
    require(all(use.classify(b) == 'positive' for b in found.values()), 'September premise differs')
    return found


def replay(study):
    panel = archive_panel(study)
    reversed_date, reversed_fields = previous_week(SOURCE_DATES[1], panel[SOURCE_DATES[1]])
    overlap = panel[SOURCE_DATES[0]]
    require(reversed_date == SOURCE_DATES[0] and reversed_fields == overlap['fields'],
            'Adjacent reported levels do not reconcile')
    derived_only = sorted({previous_week(d, x)[0] for d, x in panel.items() if x['changes']} - set(panel))
    scope_alerts = [d for d, x in panel.items() if x['counts'] and sum(x['counts'].values()) != 207]
    gap = september_trade_rows(study)
    details, summary = [], {}
    for factor, combined in sorted(CASES):
        decrease = use.subtract(outside_band(panel[START], factor), outside_band(panel[END], factor))
        check = use.extreme(a - b for a, b in product(outside_band(panel[START], factor),
                                                    outside_band(panel[END], factor)))
        require(decrease == check and use.classify(decrease) == 'positive', 'Five-week check failed')
        need = stub_requirement(gap[factor, combined], decrease, verify=True)
        summary[f'{factor}x_' + ('both_publishers' if combined else 'coarsest')] = dict(
            five_week_drawdown=use.classify(decrease), required_five_day_change=use.classify(need),
            positive_lower_bound=need[0] > 0,
            unchanged_stub_can_close=need[0] <= 0 <= need[1])
        details.append(dict(precision=factor, both_publishers=combined, weekly_proxy_low_t=decrease[0],
                            weekly_proxy_high_t=decrease[1], remainder_low_t=gap[factor, combined][0],
                            remainder_high_t=gap[factor, combined][1],
                            required_stub_low_t=need[0], required_stub_high_t=need[1]))
    public = dict(id=PLAN['id'], version=PLAN['version'], sha256_lf=fingerprints(FILES),
                  directly_published_days=SOURCE_DATES, inferred_only_previous_weeks=derived_only,
                  levels_balance_days=len(panel), movements_balance_days=sum(bool(x['changes']) for x in panel.values()),
                  consecutive_week_reconstruction_fields_equal=len(reversed_fields),
                  inconsistent_headline_sample_dates=scope_alerts,
                  observed_proxy_dates=[START, END], observed_span_days=days(START, END),
                  unmeasured_dates=[START, CALENDAR_START], unmeasured_days=days(START, CALENDAR_START),
                  complete_calendar_month_observations=0, fixed_sample_roster_verified=False,
                  conditional_cases=summary)
    return public, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    require(digest(DESIGN, True) == PLAN_HASH, 'Registered design changed')
    counts, detail = replay(args.study)
    target = area(args.study) / 'conditional_stubs_private.csv'
    if args.write:
        write_csv(target, detail)
        write_json(OUT, counts)
    else:
        require(counts == read(OUT), 'Public receipt differs')
        require(rows(target) == [{k: str(v) for k, v in r.items()} for r in detail],
                'Private sensitivity table differs')
    print(counts['conditional_cases'])


if __name__ == '__main__':
    main()

