"""Calendar check of Mysteel lithium-salt plants vs materials plants and end users.

Use Wednesday labels, not release dates. The combined downstream category does
not isolate cathode producers. Opposing signs cannot identify a shipment, its
owner or contract. Do not extend the signed survey with derived or older levels.
"""
import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path

from . import dispatch_week_pair as weekly, supplement_20261227 as supplement
from .record import ROOT, digest, fingerprints, read, require, write_json


DEST = ROOT / 'local/dispatch_20261227/month_steel'
INPUT = '04_steel/data.csv'
FILES = [*weekly.FILES, ROOT/'docs/lc_industry_reports_20261227.md', Path(__file__).resolve()]
WEEK = weekly.WEEK
HOLIDAY = date(2026, 10, 7)
# The 207-firm headline and sum of category counts disagree on two labels.
# This does not establish which firms, if any, entered or left the survey.
COUNT_WARNINGS = {date(2026, 7, 29), date(2026, 8, 26)}
INDEX_ONLY = date(2026, 9, 9)
OUTCOMES = ('salt_down_materials_up', 'salt_up_materials_down', 'both_down',
            'both_up', 'unresolved')
SUPPORTS = {'all': ('same',), 'with_prior': ('same', 'prior'),
            'with_following': ('same', 'following'), 'common': ('same', 'prior', 'following')}


def verified_input(archive):
    report = supplement.verify()
    require(supplement.INPUTS['mysteel'] == (INPUT,), 'Single signed Mysteel file')
    source = archive / INPUT
    expected = report['input_sha256_lf'][INPUT]
    require(supplement.sha(source) == expected, 'Signed Mysteel input digest')
    rows = supplement.read(source)
    index = [r for r in supplement.read(supplement.INDEX) if r['series'] == 'mysteel']
    metadata = [(r['date'], r['metric'], r.get('source') or 'Mysteel',
                 r['published'], r['status'], r['url']) for r in rows]
    signed = [(r['period'], r['field'], r['source'], r['published'], r['status'], r['url'])
              for r in index]
    require(len(rows) == report['rows']['mysteel'] and sorted(metadata) == sorted(signed),
            'Signed Mysteel labels, categories and provenance')
    require({date.fromisoformat(r['date']) for r in rows if '公开索引' in r['quality']} == {INDEX_ONLY},
            'Check provenance before changing the index-only marker')
    return rows, expected


def sign(delta, width):
    # Two independently rounded, integer-tonne endpoints can touch at one tonne.
    return 0 if abs(delta) <= width else (1 if delta > 0 else -1)


def outcome(salt, materials):
    if not salt or not materials:
        return 'unresolved'
    if salt == materials:
        return 'both_down' if salt < 0 else 'both_up'
    return 'salt_down_materials_up' if salt < 0 else 'salt_up_materials_down'


def tally(events, keys):
    # The anchor is always the end of the salt-plant change, even if shifting
    # the other side crosses a month boundary. Flat/uncertain pairs stay in n.
    result = {}
    for label, first in (('first', True), ('other', False)):
        rows = [event for event in events if event['first'] == first]
        selected = [event for event in rows if all(event[k] is not None for k in keys)]
        group = dict(calendar=len(rows), n=len(selected))
        for k in keys:
            bins = Counter(event[k] for event in selected)
            group[k] = {name: bins[name] for name in OUTCOMES}
        result[label] = group
    return result


def scan(values, width):
    begin, end = min(values), max(values)
    dates = [begin+i*WEEK for i in range(1, (end-begin)//WEEK+1)]
    changes = {d: {k: sign(values[d][k]-values[d-WEEK][k], width)
                   for k in ('upstream', 'downstream')}
               for d in dates if d in values and d-WEEK in values}
    events = []
    for d in dates:
        event = dict(ending=d.isoformat(), first=d.day <= 7, missing=d not in values,
                     missing_previous=d-WEEK not in values, holiday_gap=HOLIDAY in (d, d-WEEK))
        for name, offset in weekly.SHIFTS.items():
            day = d + offset*WEEK
            event[name] = (outcome(changes[d]['upstream'], changes[day]['downstream'])
                           if d in changes and day in changes else None)
        events.append(event)
    return {label: tally(events, keys) for label, keys in SUPPORTS.items()}, events


def analyze(rows):
    values, _ = weekly.levels(rows, 'mysteel')
    require(len(values) > 1 and all(v == int(v) for group in values.values() for v in group.values()),
            'Integer-tonne component displays on multiple Wednesdays')
    summary, events = scan(values, 1)
    direct, _ = scan(values, 0)
    # Excluding endpoints rather than only their labels also excludes the
    # next change. Keep the original calendar denominator at both boundaries.
    warnings = COUNT_WARNINGS | {INDEX_ONLY}
    for event in events:
        d = date.fromisoformat(event['ending'])
        event['count_warning'] = bool({d-WEEK, d} & COUNT_WARNINGS)
        event['index_only'] = INDEX_ONLY in (d-WEEK, d)
        event['common_warning'] = any(d+i*WEEK in warnings for i in (-2, -1, 0, 1))
    screened = {}
    for name in ('all', 'common'):
        keys = SUPPORTS[name]
        flag = 'count_warning' if name == 'all' else 'common_warning'
        usable = [dict(e, same=None) if e[flag] or e['index_only'] else e for e in events]
        screened[name] = tally(usable, keys)
    result = dict(levels=len(values), missing=sum(e['missing'] for e in events),
                  missing_first=sum(e['first'] and e['missing'] for e in events),
                  holiday_missing=any(e['missing'] and e['ending'] == HOLIDAY.isoformat() for e in events),
                  holiday_affected=sum(e['holiday_gap'] and e['same'] is None for e in events),
                  guarded=summary, exact_signs_equal=direct == summary, screened=screened)
    if direct != summary:
        result['direct'] = direct
    return result, events


def run(archive, dest=DEST):
    require(dest.resolve().is_relative_to(DEST.resolve()), 'Ignored Mysteel subdirectory only')
    rows, expected = verified_input(archive)
    summary, events = analyze(rows)
    audit = dict(input_sha256_lf={INPUT: expected}, sha256_lf=fingerprints(FILES),
                 definition='First calendar Wednesday at the end of a seven-day salt-plant change. '
                            'Materials plants and end users shift by -7, 0 or +7 days. '
                            'No imputation. Screened counts remove category-count warnings and '
                            'index-only endpoints. Neither survey membership nor physical transfers identified.',
                 summary=summary)
    detail, receipt = dest/'calendar.json', dest/'audit.json'
    if receipt.exists():
        require(read(detail) == events and read(receipt) == dict(audit, calendar_sha256=digest(detail)),
                'Weekly calendar, inputs and counts agree with the signed run')
    else:
        write_json(detail, events)
        write_json(receipt, dict(audit, calendar_sha256=digest(detail)))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--dest', type=Path, default=DEST)
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.dest), indent=2))
