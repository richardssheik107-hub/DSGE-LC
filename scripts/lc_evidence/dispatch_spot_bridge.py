"""Audit the December 27 spot supplement against the original quote clock offline."""
import argparse
from collections import Counter
from datetime import date, datetime
from decimal import Decimal
import json
from math import log
from pathlib import Path

from . import record, supplement_20261227 as supplement


TARGETS = ('2026-07-14', '2026-08-14', '2026-09-14', '2026-10-21', '2026-11-13')
ANCHORS = ('2026-05-19', '2026-06-12')
HICEND = '海证期货研究所晨评'
METRIC = 'battery_grade_lithium_carbonate_spot'
FOLDER = record.ROOT / 'local/dispatch_20261227/spot_bridge'
ORIGINAL = record.VERIFY / 'lc_evidence_emp_market_20261225.json'
BOOK = record.ROOT / 'references/lc_evidence_late_overlap_20261225.json'
SPOT_FILES = ('data.csv', 'public_daily_202607_11.csv', 'daily_proxy.csv', 'gap_checks.csv',
              'daily_status.csv', 'comparison_only.csv', 'sessions.json', 'hicend_facts.jsonl',
              'second_pass.jsonl')
require = record.require


def dec(value):
    result = Decimal(str(value))
    require(result.is_finite(), 'Non-finite observation')
    return result


def same(a, b):
    return abs(a - b) <= Decimal('0.000001')


def calendar(contracts):
    by_code = record.mapped(contracts, 'contract')
    dates = sorted({d for row in contracts for d in row['close']})
    require(all(date.fromisoformat(d).isoformat() == d for d in dates), 'Calendar dates')
    return dates, by_code


def rank(dates, day):
    return [d for d in dates if d[:7] == day[:7]].index(day) + 1


def quote(row):
    value = dec(row['value'])
    require(row['metric'] == METRIC and row['unit'] == 'CNY/t' and value > 0 and row['source'],
            'Expected battery-grade spot in CNY/t')
    return value


def verify_level(row, day, following, contracts, facts=None):
    value = quote(row)
    code = row['lc_contract']
    close, basis = dec(row['lc_close']), dec(row['basis'])
    require(row['published'] == following and close == dec(contracts[code]['close'][day]) and
            value - close == basis, 'Record must use the next report date and same-contract basis')
    if facts is not None:
        pages = facts.get(following, [])
        require(any(row['url'] == f'{u}#page={p}' and row['sha256'] == sha and
                    value == v and code == b == c and close == f and basis == s and
                    row['report_date_check'] == ('matched' if cover else 'index_only')
                    for _, u, sha, p, cover, v, b, s, c, f, status in pages if status == 'ok'),
                'Missing recorded PDF fact or inconsistent quote extraction')
    return value


def original_book(path):
    from openpyxl import load_workbook

    spec = record.read(BOOK)['spot']
    require(record.digest(path) == spec['sha256'], 'Original Dongwu workbook fingerprint')
    book = load_workbook(path, read_only=True, data_only=True)
    result = {}
    try:
        sheet = book[spec['sheet']]
        require(sheet[f"{spec['column']}{spec['header_row']}"].value == spec['header'],
                'Original Dongwu price column')
        for d, _, _, _, _, value in sheet.iter_rows(min_row=spec['header_row'] + 1, max_col=6,
                                                   values_only=True):
            if isinstance(d, datetime) and d.year == 2026 and value is not None:
                day = d.date().isoformat()
                require(day not in result and dec(value) > 0, 'Original dated price')
                result[day] = dec(value) * spec['scale']
    finally:
        book.close()
    require(max(result) == ANCHORS[-1], 'Original book cutoff')
    return result


def comparison(d, direct, proxy, old, energy=None):
    """Same-day evidence. Republished levels cannot authenticate the original series."""
    require(all(r is None or r['date'] == d for r in (direct, proxy, energy)), 'Same-day only')
    published = []
    for row in (direct, proxy, energy):
        if row is not None:
            published.append(dict(source=row['source'], value=str(quote(row)), url=row['url'],
                                  report_date=row['published'] or None,
                                  response_sha256=row['sha256'] or None))
    direct_value, proxy_value = (quote(r) if r else None for r in (direct, proxy))
    return dict(day=d, original=str(old) if old is not None else None, observations=published,
                direct_vs_proxy=None if None in (direct_value, proxy_value) else direct_value == proxy_value,
                direct_vs_original=None if None in (direct_value, old) else same(direct_value, old),
                proxy_vs_original=None if None in (proxy_value, old) else same(proxy_value, old),
                original_series_eligible=old is not None,
                earliest_availability_proved=False)


def near(dates, day, daily, energy, statuses, original, target_value):
    i = dates.index(day)
    cases = []
    for offset in (-2, -1, 1, 2):
        j = i + offset
        if not 0 <= j < len(dates):
            cases.append(dict(offset=offset, day=None, reporter_status='outside_calendar'))
            continue
        d = dates[j]
        row = daily.get(d)
        result = comparison(d, None, row, original.get(d), energy.get(d))
        if row and row['source'] == HICEND and target_value is not None:
            result['same_reporter_log_change_from_target'] = log(quote(row) / target_value)
        result.update(offset=offset, reporter_status=statuses.get(d, {}).get('status', 'outside_archive'))
        cases.append(result)
    return cases


def reconcile(archive, monthly, book):
    receipt = supplement.verify()
    folder = archive / '01_spot'
    hashes = {p: supplement.sha(folder / p) for p in SPOT_FILES}
    for name in ('data.csv', 'public_daily_202607_11.csv'):
        require(hashes[name] == receipt['input_sha256_lf'][f'01_spot/{name}'], 'Supplement input fingerprint')
    tables = {p: record.mapped(supplement.read(folder / p), 'date') for p in SPOT_FILES if p.endswith('.csv')}
    direct, mixed, daily, gaps, statuses, energy = (tables[p] for p in SPOT_FILES[:6])
    dates, contracts = calendar(record.read(folder / 'sessions.json'))
    following = dict(zip(dates, dates[1:]))
    session_set = {d for d in dates if '2026-05-01' <= d <= '2026-11-30'}
    late = {d for d in session_set if d >= '2026-07-01'}
    require(len(late) == 103 and set(statuses) == session_set and set(mixed) == late and
            all(row['report_date'] == following[d] for d, row in statuses.items()), 'Full session roster')
    require(set(direct) == set(ANCHORS + TARGETS) and all(rank(dates, d) == 10 for d in direct),
            'Fixed original tenth-session clock')
    require(set(daily) == {d for d in statuses if statuses[d]['status'] == 'ok'} and
            set(gaps) == late - set(daily) and set(mixed) == (set(daily) & late) | set(gaps),
            'One valid reporter or explicit comparison gap per session')
    facts = {}
    for name in ('hicend_facts.jsonl', 'second_pass.jsonl'):
        for text in (folder / name).read_text(encoding='utf-8-sig').splitlines():
            line = json.loads(text)
            facts.setdefault(line[0], []).append(line)
    old = original_book(book)
    signed = record.mapped(record.rows(monthly, record.read(ORIGINAL)['local_sha256']['monthly.csv']), 'day')
    for day in ANCHORS:
        r = signed[day]
        require(r['month'] == day[:7] and r['rank'] == '10' and same(dec(r['spot']), old[day]),
                'Original workbook and signed monthly anchor differ')
    for d, row in daily.items():
        require(row['source'] == HICEND, 'Single reporter for the daily proxy')
        value = verify_level(row, d, following[d], contracts, facts)
        flag = ('match' if same(value, old[d]) else 'mismatch') if d in old else ''
        require(row['original_overlap'] == flag, 'Daily original overlap flag')
    for d, row in mixed.items():
        if d in gaps:
            require(row == gaps[d] and row['quality'] == 'comparison_only' and row['source'] != HICEND,
                    'Fallback needs a visible separate source')
            verify_level(row, d, following[d], contracts)
        else:
            require(row == daily[d] and row['quality'] == 'public_proxy', 'Retain strict daily proxy')
    for d, row in energy.items():
        value = quote(row)
        require(d in late and row['quality'] == 'comparison_only' and row['published'] == d and
                row['daily_proxy_check'] == ('matched' if d in daily else 'no_valid_hicend'),
                'Separate energy comparison')
        if d in mixed:
            require(value == quote(mixed[d]), 'Overlapping energy level')

    assessments = []
    for d in ANCHORS + TARGETS:
        row, proxy = direct[d], daily.get(d)
        target = d in TARGETS
        if target:
            require(proxy is not None and row['quality'] == 'public_proxy' and row['source'] != HICEND and
                    d not in old and (row['hicend_url'], row['hicend_report_date'], row['hicend_sha256']) ==
                    (proxy['url'], proxy['published'], proxy['sha256']), 'Target corroboration lineage')
        else:
            require(row['quality'] == 'overlap_only', 'Anchors are overlap checks')
        result = comparison(d, row, proxy, old.get(d), energy.get(d))
        require(result['direct_vs_proxy' if target else 'direct_vs_original'], 'Target or anchor level mismatch')
        stamp = date.fromisoformat(row['published']) if row['published'] else None
        require(stamp is None or stamp >= date.fromisoformat(d), 'Publication precedes quote date')
        result.update(rank=10, direct_explicit_smm='明引 SMM' in row['source'],
                      original_series_eligible=not target, proxy_status=statuses[d]['status'],
                      neighbors=near(dates, d, {**daily, **gaps}, energy, statuses, old,
                                     quote(proxy) if proxy else None))
        assessments.append(result)

    switches = [dict(left=a, right=b, left_source=mixed[a]['source'], right_source=mixed[b]['source'])
                for a, b in zip(sorted(late), sorted(late)[1:]) if mixed[a]['source'] != mixed[b]['source']]
    counts = dict(new_original=0, targets_same_day_levels=len(TARGETS), original_anchors=len(ANCHORS),
                  explicit_smm_target_citations=sum(r['direct_explicit_smm'] for r in assessments[2:]),
                  daily_proxy=len(late)-len(gaps), gap_comparison=len(gaps), source_switches=len(switches),
                  original_daily_overlap=dict(Counter(r['original_overlap'] for r in daily.values()
                                                      if r['original_overlap'])),
                  target_same_reporter_changes=len(TARGETS)-1)
    return dict(counts=counts, observations=assessments, source_switches=switches,
                target_proxy_changes=[dict(left=a, right=b, nominal_log_change=log(quote(daily[b])/quote(daily[a])))
                                      for a, b in zip(TARGETS, TARGETS[1:])],
                missing_daily={d: statuses[d] for d in sorted(set(statuses)-set(daily))},
                measurement=dict(new_original='none; original upstream series and vintage unproved',
                                 proxy='retrospective levels from the same reporter, not primary-series observations',
                                 originals='Dongwu workbook F column and signed monthly mirror',
                                 futures='archive checks printed active contract only; not the original next-month future'),
                supplement_inputs_sha256_lf=hashes,
                original_inputs_sha256={'workbook': record.digest(book), 'monthly': record.digest(monthly)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('archive', 'monthly', 'book'):
        parser.add_argument(f'--{key}', required=True, type=Path)
    args = parser.parse_args()
    report = reconcile(args.archive, args.monthly, args.book)
    path = FOLDER / 'audit.json'
    require(path.resolve().is_relative_to(record.ROOT / 'local'), 'Private destination')
    if path.exists():
        require(report == record.read(path), 'Existing private audit differs')
    else:
        record.write_json(path, report)
    print(json.dumps(report['counts'], ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
