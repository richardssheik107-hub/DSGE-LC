"""#513. Historical steel-survey quantities at certified inventory openings."""

import argparse
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from . import delivery_book_report as report, delivery_parent as parent
from .record import ROOT, digest, fingerprints, mapped, private_directory, read, require, rows, write_json


BOOK, TAIL = report.b, report.t0
COORDS = ('previous_stock', 'previous_output', 'plan')
VARIANTS = parent.VARIANTS
DEPTH = 4
FILES = list(dict.fromkeys([*parent.FILES, Path(__file__).resolve()]))


@dataclass(frozen=True)
class Measure:
    value: float
    half: float
    published: str
    source: str
    safe_day: str

    def __post_init__(self):
        require(np.isfinite([self.value, self.half]).all() and self.value > self.half >= 0.
                and self.source and self.published and self.safe_day >= self.published[:10],
                'Positive signed observation and display interval')


def month_offset(date, steps):
    y, m = map(int, date.split('-'))
    y, m = divmod(12 * y + m - 1 + steps, 12)
    return f'{y:04}-{m + 1:02}'


def measure(record, value, stamp, source, half=None, safe_day=None):
    return Measure(float(record[value]), float(record[half]) if half and record.get(half) else 0.,
                   record[stamp], record[source], safe_day or record[stamp][:10])


def opening_groups(calendar):
    groups = {}
    for section, dates in calendar.items():
        for date, item in dates.items():
            layer = int(date == '2026-03')
            opening = month_offset(date, -2 - layer)
            require(item['date'] == date and item['month'] == opening and item['layer'] == layer
                    and item['root'] == month_offset(opening, 1), 'Exact dated opening and scoring layer')
            identity = dict(section=section, **{k: item[k] for k in ('month', 'root', 'opening',
                            'published', 'volume_release', 'source', 'plan_source')})
            group = groups.setdefault(opening, dict(**identity, targets=[], deadline=item['deadline']))
            require(all(group[k] == v for k, v in identity.items()), 'One observed opening vintage')
            group['targets'].append(date)
            group['deadline'] = min(group['deadline'], item['deadline'])
    require(len(groups) == 26 and sum(len(v['targets']) for v in groups.values()) == 27
            and groups['2025-12']['targets'] == ['2026-02', '2026-03'],
            'Certified monthly calendar including the repeated December opening')
    return dict(sorted(groups.items()))


def verify_book(study, base):
    """Verify every four-period A/B calendar without loading first-innovation results."""
    calendars, receipts = {}, {}
    for section, source in report.SOURCES.items():
        dates = source.vintages(study, 'A')
        require(dates == source.vintages(study, 'B') and set(dates) == set(source.DATES),
                'Identical source vintage for both replicas')
        calendars[section] = dates
        suffix = '' if section == 'book' else '\u540e\u6bb5'
        archive = base / ('\u4ea4\u4ed8\u6811' + suffix + 'A')
        dirs = [base / ('\u4ea4\u4ed8\u590d\u6838' + suffix + v) for v in 'AB']
        receipts[section] = {}
        for design in report.designs([DEPTH]):
            rule = report.replicas(*dirs, design)
            left, right = (report.record(folder, archive, *design) for folder in dirs)
            signature, (_, date_rows, _) = left
            require(signature == right[0] and signature['scope'] == section, 'Identical accepted A/B archive')
            neutral = [row for row in date_rows if int(row['shift']) == 0]
            require(len(neutral) == len(dates) and {row['date'] for row in neutral} == dates.keys(),
                    'Exact neutral calendar, including failures')
            for row in neutral:
                date = row['date']
                anchor = dates[date]
                require(row['balance'] == anchor['month'] and int(row['layer']) == anchor['layer']
                        and row['status'] in ('accepted', 'failed'), 'Same signed opening identity')
                if row['status'] == 'accepted':
                    require(float(row['opening']) == anchor['opening'], 'Same signed inventory cover')
            receipts[section][signature['name']] = dict(**rule, index=signature['index'],
                                                       tables=signature['local_sha256'])
    return opening_groups(calendars), receipts


def read_survey(study, version):
    market = study / '\u771f\u5b9e\u6821\u51c6_20261225' / ('\u5e02\u573a' + version) / 'monthly.csv'
    issues = study / '\u5b9e\u636e\u6821\u6838_20261225' / ('\u6392\u4ea7' + version) / 'issues.csv'
    vintage = study / '\u6570\u636e\u5f52\u6863_20261226'
    survey = vintage / ('\u5f52\u6863' + version) / '10_surveys'
    clock = vintage / ('\u62ab\u9732\u65f6\u70b9' + version)
    paths = dict(market=market, issues=issues, survey_receipt=survey.parent / 'audit.json',
                 production=survey / '\u78b3\u9178\u9502\u4ea7\u91cf\u4e0e\u6392\u4ea7.csv',
                 stock=survey / '\u51b6\u70bc\u5382\u6708\u5e93\u5b58.csv',
                 clock_receipt=clock / 'audit.json', clock_table=clock / TAIL.clk.TABLE)
    hashes = {name: digest(path) for name, path in paths.items()}
    markets = mapped(rows(market, read(BOOK.level.PIN['emp_market'])['local_sha256']['monthly.csv']), 'month')
    plans = mapped(rows(issues, read(BOOK.level.PIN['live_plan'])['local_sha256']['issues.csv']), 'target')
    production, inventory, clocks = TAIL.sources(study, version)
    require(hashes == {name: digest(path) for name, path in paths.items()}, 'Stable survey evidence')
    return (markets, plans, production, inventory, clocks), hashes


def old_measurements(month, prior, item, market, plans):
    live = plans[item['root']]
    current = measure(live, 'prior', 'forecast', 'plan_source', 'prior_half')
    stock = measure(market[month], 'mysteel', 'published', 'stock_url')
    before = market.get(prior, {})
    previous_stock = (measure(before, 'mysteel', 'published', 'stock_url')
                      if before.get('mysteel') else None)
    outcome = plans.get(month)
    if outcome is None:
        return stock, current, (previous_stock, None, None)
    reported = measure(outcome, 'reported', 'release', 'report_source', 'actual_half')
    require(reported == current, 'Actual production matches the originally anchored bulletin')
    previous_output = measure(outcome, 'prior', 'forecast', 'plan_source', 'prior_half')
    plan = measure(outcome, 'planned', 'forecast', 'plan_source', 'plan_half')
    if prior in plans:
        require(measure(plans[prior], 'reported', 'release', 'report_source', 'actual_half')
                == previous_output, 'Same prior actual and announced plan bulletin')
    return stock, current, (previous_stock, previous_output, plan)


def signed_survey(record, clocks, metric):
    source, published = record['\u6765\u6e90'], record['\u53d1\u5e03\u65f6\u70b9']
    clock = clocks[source]
    require(clock['period'] == record['\u7edf\u8ba1\u6708'] and clock['shown'] == published
            and clock['screened'] == '1', 'Same screened survey and dated release')
    return measure(record, metric, '\u53d1\u5e03\u65f6\u70b9', '\u6765\u6e90', safe_day=clock['safe_day'])


def extension_measurements(month, prior, production, inventory, clocks):
    stock = signed_survey(inventory[month], clocks, '\u6570\u91cf\u5428')
    current = signed_survey(production[month], clocks, '\u8c03\u7814\u4ea7\u91cf\u5428')
    previous_stock = (signed_survey(inventory[prior], clocks, '\u6570\u91cf\u5428')
                      if prior in inventory else None)
    previous_output, plan = None, None
    if prior in production:
        old = production[prior]
        previous_output = signed_survey(old, clocks, '\u8c03\u7814\u4ea7\u91cf\u5428')
        if old['\u4e0b\u6708'] == month and old['\u4e0b\u6708\u8ba1\u5212\u5428']:
            require(clocks[old['\u6765\u6e90']]['plan_month'] == month, 'Dated next-month production plan')
            plan = signed_survey(old, clocks, '\u4e0b\u6708\u8ba1\u5212\u5428')
    return stock, current, (previous_stock, previous_output, plan)


def corners(bounds, denominator):
    numerators = list(product(*bounds))
    return sorted({tuple(value / d for value in row) for row in numerators for d in denominator})


def intervals(vertices, dimensions):
    return {key: [min(col), max(col)] for key, col in zip(dimensions, zip(*vertices), strict=True)}


def ratio_boxes(stock, output, previous, cover):
    require(cover == stock.value / output.value and len(previous) == len(COORDS),
            'Preserve the exact anchored current stock-to-output ratio')
    available = [(key, value) for key, value in zip(COORDS, previous, strict=True) if value is not None]
    dimensions = [key for key, _ in available]
    vertices, anchored_vertices, anchor_denominator = {}, {}, {}
    for variant in VARIANTS:
        rounding = variant != VARIANTS[0]
        wider = variant == VARIANTS[-1]
        half = output.half if rounding else 0.
        denominator = (output.value - half, output.value + half)
        widths = [(.5 if wider else 0.) if key == COORDS[0] else (v.half if rounding else 0.)
                  for key, v in available]
        bounds = [(v.value - w, v.value + w) for (_, v), w in zip(available, widths, strict=True)]
        require(all(lo > 0. for lo, _ in bounds), 'Positive observation box')
        # H_m/Y_m is the printed-center ratio. Express the implied range of
        # Y_m in deviations from the center to preserve the point round trip.
        conditional_half = .5 / cover if wider else 0.
        restricted = (max(denominator[0], output.value - conditional_half),
                      min(denominator[1], output.value + conditional_half))
        require(0. < restricted[0] <= output.value <= restricted[1], 'Anchored denominator remains feasible')
        vertices[variant] = [list(v) for v in corners(bounds, denominator)]
        anchored_vertices[variant] = [list(v) for v in corners(bounds, restricted)]
        anchor_denominator[variant] = list(restricted)
    return dict(dimensions=dimensions, vertices=vertices, anchored_vertices=anchored_vertices,
                intervals={k: intervals(z, dimensions) for k, z in vertices.items()},
                anchored_intervals={k: intervals(z, dimensions) for k, z in anchored_vertices.items()},
                anchor_denominator=anchor_denominator)


def observations(groups, survey):
    market, plans, production, inventory, clocks = survey
    result = {}
    for month, item in groups.items():
        prior = month_offset(month, -1)
        stock, output, previous = (
            old_measurements(month, prior, item, market, plans) if item['section'] == 'book'
            else extension_measurements(month, prior, production, inventory, clocks)
        )
        require((stock.source, stock.published, output.source, output.published) ==
                (item['source'], item['published'], item['plan_source'], item['volume_release']),
                'Read the anchored releases rather than a subsequent revision')
        available, missing = [], {}
        for key, m in zip(COORDS, previous, strict=True):
            why = None
            if m is None:
                why = 'no_same_vintage_observation'
            elif m.safe_day >= item['deadline'][:10]:
                why = 'not_before_scoring_bulletin'
            elif key == COORDS[0] and m.safe_day > stock.safe_day:
                why = 'later_stock_vintage'
            elif key != COORDS[0] and m.published >= output.published:
                why = 'later_production_bulletin'
            if why is not None:
                missing[key] = why
            available.append(None if why else m)
        geometry = ratio_boxes(stock, output, available, item['opening'])
        result[month] = dict(previous_month=prior, targets=item['targets'], section=item['section'],
                             deadline=item['deadline'], missing=missing, **geometry,
                             anchor=dict(stock=asdict(stock), output=asdict(output), cover=item['opening']),
                             observed={k: asdict(m) for k, m in zip(COORDS, available, strict=True)
                                       if m is not None})
    return result


def panel(study, base):
    """Return the private historical-survey inputs; both replicas must agree."""
    require(not study.resolve().is_relative_to(ROOT) and not base.resolve().is_relative_to(ROOT),
            'Keep authorized private inputs outside the repository')
    groups, receipts = verify_book(study, base)
    data, hashes = {}, {}
    for version in 'AB':
        survey, hashes[version] = read_survey(study, version)
        data[version] = observations(groups, survey)
    require(data['A'] == data['B'], 'Independent replicas match quantities, clocks and intervals')
    return dict(id=513, depth=DEPTH, months=data['A'], sources=receipts, input_sha256=hashes,
                sha256_lf=fingerprints(FILES))


def run(study, base, dest):
    require(not dest.resolve().is_relative_to(ROOT), 'Private output outside the repository')
    result = panel(study, base)
    write_json(private_directory(dest) / 'previous_survey.json', result)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for name in ('study', 'base', 'dest'):
        cli.add_argument('--' + name, type=Path, required=True)
    value = run(**vars(cli.parse_args()))
    print('Verified previous-survey availability for', len(value['months']), 'opening months')
