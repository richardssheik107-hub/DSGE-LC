"""Audit natural-month route levels and same-source changes in the December 27 supplement."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import subprocess

from . import supplement_20261227 as supplement
from .record import ROOT, digest, read, require, write_json


DEST = ROOT / 'local/dispatch_20261227/route_bridge'
INPUT = '02_output/data.csv'
TH, HC, WK, DY = '通惠期货', '海证期货', '五矿期货', '大越期货'
SP, MI, LA, RE, CO = '锂辉石', '锂云母', '盐湖', '回收', '锂精矿'
ROUTES = (SP, MI, LA, RE)
AGENCIES = (TH, HC, WK, DY)
RATIO = '辉石/云母'
PREFIX = '碳酸锂产量_'
SOURCE_NOTES = {
    TH: 'Use each directly printed route through July; August grade aggregates and rates cannot recover route output.',
    HC: 'Use the separately reported levels; omit any adjacent change that disagrees with the published increment.',
    WK: 'October historical edition, with the earlier edition checked separately. Total also includes slag and processing.',
    DY: 'Indexed tables only. Concentrate remains its own label, and the November candidate is not a verified table row.',
}


def shift(month, steps):
    year, m = divmod(month.year * 12 + month.month - 1 + steps, 12)
    return date(year, m + 1, 1)


@dataclass(frozen=True)
class Entry:
    value: Decimal
    published: date
    issue: date
    evidence: str
    sha: str

    @property
    def marked_day(self):
        return max(self.published, self.issue)

    @property
    def bounds(self):
        center = Fraction(self.value)
        half_step = Fraction(Decimal(1).scaleb(self.value.as_tuple().exponent)) / 2
        return center - half_step, center + half_step


def entry(row, month):
    require(row['unit'] == '吨', 'Expected physical LC tonnes; preserve other units separately')
    value = Decimal(row['value'])
    require(value.is_finite() and value > 0, 'Invalid route observation')
    pub, issue = (date.fromisoformat(row[key]) for key in ('published', 'report_date'))
    require(min(pub, issue) >= shift(month, 1), 'Historical observation marked before month closed')
    sha = row['sha256']
    require(not sha or len(sha) == 64 and all(c in '0123456789abcdef' for c in sha), 'Source fingerprint')
    return Entry(value, pub, issue, 'pdf' if sha else 'index_only', sha)


def load(rows):
    table = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        source = row['source']
        month = date.fromisoformat(row['date'] + '-01')
        route = row['metric'].removeprefix(PREFIX)
        routes = (CO, *ROUTES[1:]) if source == DY else ROUTES
        require(source in AGENCIES and row['metric'] == PREFIX + route and route in routes,
                'Unrecognized original route or source')
        require(route not in table[source][month], 'Repeated source/month/route')
        line = entry(row, month)
        require((line.evidence == 'index_only') == (source == DY), 'Expected edition evidence tier')
        table[source][month][route] = line
    for source, panel in table.items():
        routes = {CO, *ROUTES[1:]} if source == DY else set(ROUTES)
        for lines in panel.values():
            require(set(lines) == routes, 'Incomplete monthly table')
            require(len({(e.published, e.issue, e.sha) for e in lines.values()}) == 1,
                    'Routes from different editions within one month')
    return table


def sign(before, after):
    return (after[0] > before[1]) - (after[1] < before[0])


def level(lines, name):
    if name != RATIO:
        return lines[name].bounds
    lo, hi = lines[SP].bounds
    d_lo, d_hi = lines[MI].bounds
    require(d_lo > 0, 'Positive ratio denominator across display interval')
    return lo / d_hi, hi / d_lo


def clock(month, groups):
    entries = [e for lines in groups for e in lines.values()]
    known = max(e.marked_day for e in entries)
    return dict(marked_day=known.isoformat(), all_pdf=all(e.evidence == 'pdf' for e in entries),
                before_next_open=known < shift(month, 1), before_second_open=known < shift(month, 2))


def agreement(a, b):
    if a.value == b.value:
        return 'exact'
    return 'separate' if sign(a.bounds, b.bounds) else 'rounding_compatible'


def compare(table, break_routes):
    """Keep scope mismatches separate from measurement and revision disagreements."""
    levels, changes, aliases = [], [], []
    for left, right in combinations((s for s in AGENCIES if s in table), 2):
        pair = [left, right]
        a, b = (table[source] for source in pair)
        common = a.keys() & b.keys()
        for month in sorted(common):
            current = (a[month], b[month])
            routes = set(current[0]) & set(current[1])
            mark = clock(month, current)
            for name in (name for name in ROUTES if name in routes):
                e, f = (part[name] for part in current)
                levels.append(dict(pair=pair, month=month.isoformat()[:7], route=name,
                                   level=agreement(e, f), gap_t=str(e.value - f.value), **mark))
            if DY in pair:
                aliases.append(dict(pair=pair, month=month.isoformat()[:7], labels=[SP, CO],
                                    status='scope_unresolved', **mark))
            previous = shift(month, -1)
            if previous not in common:
                continue
            past = (a[previous], b[previous])
            for name in (*[n for n in ROUTES if n in routes], *([RATIO] if {SP, MI} <= routes else [])):
                fields = (SP, MI) if name == RATIO else (name,)
                blocked = any((source, month, f) in break_routes for source in pair for f in fields)
                x, y = [sign(level(p, name), level(c, name)) for p, c in zip(past, current, strict=True)]
                judgment = 'unresolved' if 0 in (x, y) else 'same' if x == y else 'opposite'
                changes.append(dict(pair=pair, month=month.isoformat()[:7], route=name,
                                    direction=judgment, signs=[x, y], increment_conflict=blocked,
                                    **clock(month, (*past, *current))))
    return dict(levels=levels, changes=changes, label_mismatches=aliases)


def continuity(table, break_routes):
    """Describe feasible within-provider comparisons, without joining calendars."""
    evidence = {}
    for source, panel in table.items():
        transitions = [
            clock(month, (panel[shift(month, -1)], panel[month]))
            for month in sorted(panel) if shift(month, -1) in panel
            and not any((source, month, route) in break_routes for route in panel[month])
        ]
        evidence[source] = dict(levels=len(panel), adjacent_changes=len(transitions),
                                pdf_backed_changes=sum(r['all_pdf'] for r in transitions),
                                marked_before_next_open=sum(r['before_next_open'] for r in transitions),
                                marked_before_second_open=sum(r['before_second_open'] for r in transitions))
    return evidence


def count(rows, field, options):
    counts = Counter(r[field] for r in rows)
    return {k: counts[k] for k in options}


def summary(result):
    levels, changes = (result[k] for k in ('levels', 'changes'))
    primary = [r for r in changes if r['route'] != RATIO]
    eligible = [r for r in primary if not r['increment_conflict']]
    ratio = [r for r in changes if r['route'] == RATIO and not r['increment_conflict']]
    opts = ('same', 'opposite', 'unresolved')
    pdf = [r for r in eligible if r['all_pdf']]
    return dict(level_pairs=len(levels), levels=count(levels, 'level', ('exact', 'rounding_compatible', 'separate')),
                indexed_level_pairs=sum(not r['all_pdf'] for r in levels),
                label_mismatches=len(result['label_mismatches']), changes=len(primary),
                increment_conflicts=len(primary) - len(eligible), direction=count(eligible, 'direction', opts),
                pdf_direction=count(pdf, 'direction', opts), ratio_direction=count(ratio, 'direction', opts),
                level_before_next_open=sum(r['before_next_open'] for r in levels),
                level_before_second_open=sum(r['before_second_open'] for r in levels),
                change_before_next_open=sum(r['before_next_open'] for r in eligible),
                change_before_second_open=sum(r['before_second_open'] for r in eligible),
                change_pdf_before_second_open=sum(r['before_second_open'] for r in pdf))


def wk_page(path, names):
    data = subprocess.check_output(['pdftotext', '-layout', '-enc', 'UTF-8', '-f', '5', '-l', '5',
                                    str(path), '-']).decode('utf8')
    rows = {}
    for line in data.splitlines():
        label, sep, cells = line.partition('吨')
        if not sep:
            continue
        label = ''.join(label.split()).split('其中：')[-1].removeprefix('供给量')
        if label.endswith('碳酸锂产量总'):
            label = '碳酸锂产量总'
        if label in names:
            require(label not in rows, 'Repeated Wukuang balance line')
            rows[label] = [int(cell) for cell in cells.split()]
    require(set(rows) == set(names), 'Wukuang original production lines')
    return rows, ''.join(data.split())


def check_originals(folder, table, hicend, tonghui):
    from . import emp_late as late, production_followup as follow

    refs = late.protocol()
    hc, sheet, conflicts = late.hicend(hicend, refs)
    h_keys = {r['month']: r['report'] for r in sheet}
    th_meta = read(follow.REG)['sources']['th0828']
    th_file = tonghui / th_meta['file']
    require(digest(th_file) == th_meta['sha256'], 'Tonghui original edition')
    th = follow.report(th_file, th_meta)
    for agency, panel in ((TH, table[TH]), (HC, table[HC])):
        for month, group in panel.items():
            key = month.isoformat()[:7]
            if agency == HC:
                original, meta = hc[key], refs['sources'][h_keys[key]]
            else:
                original, meta = [th[key][field] for field in follow.ROUTES], th_meta
            require([group[r].value for r in ROUTES] == original
                    and all(e.sha == meta['sha256'] and e.issue.isoformat() == meta['issue']
                            for e in group.values()), 'Original route values and dates')
    broken = {(HC, date.fromisoformat(row['month'] + '-01'), route)
              for row in sheet if conflicts.get(row['month'])
              for route, name in zip(ROUTES, follow.ROUTES, strict=True) if row[name + '_gap'] != 0}

    wk, old = (folder / name for name in ('wk1026.pdf', 'wk0927.pdf'))
    sha = digest(wk)
    require(all(e.sha == sha for g in table[WK].values() for e in g.values()), 'Wukuang October original')
    additional = ('锂渣提锂', '硫酸锂代加工', '碳酸锂产量总')
    latest, page = wk_page(wk, (*ROUTES, *additional))
    previous, old_page = wk_page(old, ROUTES)
    require('9月E' in page and '8月E' in old_page, 'Distinguish historical months from forecast columns')
    balance = {(r['date'], r['metric']): r for r in supplement.read(folder / 'wk_balance.csv')}
    total_months = 0
    for month, group in table[WK].items():
        for name in ROUTES:
            require(group[name].value == latest[name][month.month - 1], 'Wukuang route transcription')
            if month.month < 8:
                require(group[name].value == previous[name][month.month - 1], 'Wukuang earlier vintage')
        extras = [latest[f][month.month - 1] for f in additional]
        for name, value in zip(additional, extras, strict=True):
            row = balance[(month.isoformat()[:7], name)]
            require(row['sha256'] == sha and row['unit'] == '吨' and Decimal(row['value']) == value,
                    'Wukuang wider production balance transcription')
        part = sum(e.value for e in group.values())
        require(part + sum(extras[:2]) == extras[2], 'Four routes plus two distinct streams')
        total_months += part < extras[2]

    month = '2026-08'
    grades = [late.grade_report(hicend / m['file'], m)[month]['total']
              for m in (refs['sources'][k] for k in ('th0911', 'th1109'))]
    wk_four = sum(e.value for e in table[WK][date.fromisoformat(month + '-01')].values())
    dy = {r['date']: r for r in supplement.read(folder / 'dy_balance.csv') if r['metric'] == '碳酸锂产量'}
    for d, lines in table[DY].items():
        row = dy[d.isoformat()[:7]]
        require(row['unit'] == '吨' and Decimal(row['value']) == sum(e.value for e in lines.values()),
                'Dayue indexed route totals and balance transcription')
    return broken, dict(tonghui_pdf_months=len(table[TH]), hicend_pdf_months=len(table[HC]),
                        wukuang_pdf_months=len(table[WK]), wukuang_earlier_overlap=sum(d.month < 8 for d in table[WK]),
                        wukuang_wider_total_months=total_months, dayue_indexed_months=len(table[DY]),
                        august_grade_editions_matching_four_routes=sum(total == wk_four for total in grades))


def run(archive, hicend, tonghui, dest=DEST):
    archive, hicend, tonghui = (p.resolve() for p in (archive, hicend, tonghui))
    dest = dest.resolve()
    require(dest.is_relative_to(DEST) and all(not p.is_relative_to(ROOT) for p in (archive, hicend, tonghui)),
            'External source roots and a private output directory')
    path = dest / 'audit.json'
    require(path.resolve() == path, 'No redirected audit output')
    _, receipt = supplement.project(archive)
    require(receipt == supplement.verify(), 'Verify supplement prior to route bridge')
    panel = load(supplement.read(archive / INPUT))
    require(supplement.sha(archive / INPUT) == receipt['input_sha256_lf'][INPUT], 'Verified input retained')
    breaks, originals = check_originals(archive / '02_output', panel, hicend, tonghui)
    result = compare(panel, breaks)
    public = dict(**summary(result), **originals)
    quantities = {source: {d.isoformat()[:7]: {k: {f: str(v) for f, v in asdict(e).items()}
                                             for k, e in group.items()} for d, group in panel[source].items()}
                  for source in AGENCIES}
    payload = dict(method=SOURCE_NOTES, clock='Latest marked report or upload date, actual first release unverified.',
                   supplement_sha256_lf=receipt['input_sha256_lf'][INPUT],
                   source_sha256_lf=digest(Path(__file__), lf=True), counts=public,
                   same_source_support=continuity(panel, breaks),
                   auxiliary_sha256={name: digest(archive / '02_output' / name) for name in
                                     ('wk0927.pdf', 'wk1026.pdf', 'wk_balance.csv', 'dy_balance.csv')},
                   quantities=quantities, **result)
    if path.exists():
        require(read(path) == payload, 'Existing private route audit differs')
    else:
        write_json(path, payload)
    return public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--hicend', type=Path, required=True, help='signed #326 source folder')
    parser.add_argument('--tonghui', type=Path, required=True, help='signed #252 source folder')
    parser.add_argument('--dest', type=Path, default=DEST)
    print(json.dumps(run(**vars(parser.parse_args())), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
