"""#525. Compare frozen expense magnitudes with the conditional #518 wedge intervals."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
import json
from math import inf, isfinite
from pathlib import Path

import numpy as np

from . import delivery_capacity_joint as joint
from . import delivery_dispatch_check as dispatch
from . import delivery_dispatch_envelope as relax
from . import live_ore_event as event
from . import live_ore_report as event_report
from . import live_relative_ore as ore
from .record import (ROOT, close, digest, finish, fingerprints, mapped, months,
                     private_directory, read, require, rows)

DESIGN = ROOT / 'references/lc_evidence_delivery_cost_pass_20261226.json'
DESIGN_SHA = 'e1b8d4d04e2267edc9b6096f67eac5d21de6346ef09e303596f2aad89de4ccf9'
WHOLE = (0., 1.)
EPS = 1.e-8
CLOCKS = ('same', 'lag')


@dataclass(frozen=True)
class Edge:
    """Monotone log ratio and increasing unsubsidized marginal difference on one edge."""
    physical: tuple
    output: tuple
    difference: tuple
    parent_log_ratio: float
    total: float
    toll: tuple

    def inverse(self, change):
        frac = float(np.exp(-np.logaddexp(0., -(self.parent_log_ratio + change))))
        return (self.total + sum(self.toll)) * frac - self.toll[0]

    def interval(self, band):
        a, b = band
        qlo, qhi = self.output
        if a > b or a > qhi or b < qlo:
            return None
        lo, hi = self.physical
        if lo == hi:
            return (-inf, inf)
        dlo, dhi = self.difference

        def marginal(change):
            x = min(hi, max(lo, self.inverse(change)))
            return dlo + (dhi - dlo) * (x - lo) / (hi - lo)

        return (-inf if b >= qhi else -marginal(b),
                inf if a <= qlo else -marginal(a))


def edge_geometry(t, x, v, compatible):
    model = relax.model
    m = t.m
    parent = model.levels(t, x[0], v[0])
    child = model.levels(t, x[1], v[1])
    parent_ratio = np.repeat(relax.ratio(parent['q']), 8)
    slots = m.positive_anchor[19:22] * np.exp(v[1][:, 19:22]) * m.other
    limits = relax.bounds(child['owned'], child['toll'], m.usable * slots, True)
    require(np.array_equal(limits['valid'], compatible['valid'].ravel()),
            'Same ordered physical edge validity as #518')
    np.testing.assert_allclose((limits['lower'] - parent_ratio)[limits['valid']],
                               compatible['lower'].ravel()[limits['valid']], atol=1.e-12, rtol=0.)
    np.testing.assert_allclose((limits['upper'] - parent_ratio)[limits['valid']],
                               compatible['upper'].ravel()[limits['valid']], atol=1.e-12, rtol=0.)
    pressure = m.kR * v[1][:, 22:24]
    owned = child['owned'][:, :2]
    total = owned.sum(1)
    base = m.c0.q / m.A
    low, high = limits['sc_lower'], limits['sc_upper']

    def difference(first):
        second = total - first
        return (m.slopes[0] * (first / slots[:, 0] - base) + pressure[:, 0]
                - m.slopes[1] * (second / slots[:, 1] - base) - pressure[:, 1])

    d_low, d_high = difference(low), difference(high)
    geometry = [None if not valid else Edge(
        (float(low[i]), float(high[i])),
        (float(limits['lower'][i] - parent_ratio[i]), float(limits['upper'][i] - parent_ratio[i])),
        (float(d_low[i]), float(d_high[i])), float(parent_ratio[i]), float(total[i]),
        tuple(map(float, child['toll'][i, :2])),
    ) for i, valid in enumerate(limits['valid'])]
    rate = m.p.m_bar * np.exp(x[1][:, 1])
    require(rate.shape == (64,) and np.isfinite(rate).all() and (rate > 0.).all(),
            'Original own-line material rate at each signed child')
    return geometry, rate


def interval_sets(geometry, observed, bound):
    a, b = observed
    pairings = {'inner': (a + EPS, b - EPS), 'nominal': (a, b), 'outer': (a - EPS, b + EPS)}
    values = [{k: edge.interval(q) if edge else None for k, q in pairings.items()}
              for edge in geometry]
    for n, z in enumerate(values):
        nominal = z['nominal']
        require((nominal is not None) == bool(bound['eligible'].ravel()[n]),
                'Nominal inverse covers exactly the original compatible edges')
        if nominal is not None:
            closest = min(nominal[1], max(nominal[0], 0.))
            close(closest, float(bound['signed'].ravel()[n]), EPS)
            outer = z['outer']
            require(outer is not None and outer[0] <= nominal[0] <= nominal[1] <= outer[1],
                    'Expanded observations include the original closed interval')
            if z['inner'] is not None:
                low, high = z['inner']
                require(nominal[0] <= low <= high <= nominal[1],
                        'Shrunken observations fit inside the original closed interval')
    return values


def fraction_range(interval, amount):
    if interval is None:
        return None
    low, high = interval
    if amount == 0.:
        return WHOLE if low <= 0. <= high else None
    first, last = sorted((low / amount, high / amount))
    left, right = max(0., first), min(1., last)
    return (left, right) if left <= right else None


def union(ranges):
    merged = []
    for low, high in sorted(interval for interval in ranges if interval is not None):
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(high, merged[-1][1]))
        else:
            merged.append((low, high))
    return merged


def admits(intervals, fraction):
    return any(lo <= fraction <= hi for lo, hi in intervals)


def fixed_coverage(date_unions):
    """The maximum count is attained at a left endpoint of a closed component."""
    lefts = {lo for intervals in date_unions for lo, _ in intervals}
    return max((sum(admits(intervals, key) for intervals in date_unions) for key in lefts), default=0)


def finite_interval(interval):
    if interval is None:
        return None
    return [value if isfinite(value) else None for value in interval]


def qualify(inner, outer):
    require(not inner or outer, 'Sufficient coverage implies possible coverage')
    return 'feasible' if inner else 'ambiguous' if outer else 'excluded'


def evaluate(paths, geometry, rates, weights, input_logs):
    if input_logs is None:
        return dict(cause='missing_cost', full='missing_cost', variable='missing_cost',
                    inner=[], outer=[WHOLE])
    # #409 normalization applies to each original child's own material rate.
    amounts = []
    logs = np.asarray(input_logs)
    for rate in rates:
        spodumene, mica = event.costs(float(rate), weights, logs)
        amounts.append(float(spodumene - mica))
    require(all(isfinite(v) for v in amounts), 'Finite original-state expense differential')
    sets = {kind: union(fraction_range(z[kind], amount)
                        for z, amount in zip(paths, amounts, strict=True))
            for kind in ('inner', 'nominal', 'outer')}
    if any(edge is None for edge in geometry):
        sets['outer'] = [WHOLE]
    inner, outer = sets['inner'], sets['outer']
    full = qualify(admits(inner, 1.), admits(outer, 1.))
    variable = qualify(bool(inner), bool(outer))
    cause = 'observed'
    if variable == 'excluded':
        attempted = [(z['outer'], a) for z, a in zip(paths, amounts, strict=True)
                     if z['outer'] is not None]
        can_point = any((a > 0. and w[1] >= 0.) or (a < 0. and w[0] <= 0.) or
                        (a == 0. and w[0] <= 0. <= w[1]) for w, a in attempted)
        cause = ('insufficient_amount' if can_point else 'direction_or_zero'
                 if attempted else 'physically_separated')
    return dict(cause=cause, full=full, variable=variable, **sets, expense_difference=amounts)


def summarize(cases):
    answer = {}
    for rule, series in cases.items():
        answer[rule] = {}
        for timing in CLOCKS:
            dates = [z[timing] for z in series.values()]
            guaranteed = fixed_coverage([z['inner'] for z in dates])
            possible = fixed_coverage([z['outer'] for z in dates])
            require(0 <= guaranteed <= possible <= len(dates), 'Ordered fixed coverage bounds')
            answer[rule][timing] = dict(
                n=len(dates),
                full=dict(Counter(z['full'] for z in dates)),
                variable=dict(Counter(z['variable'] for z in dates)),
                fixed_all=qualify(guaranteed == len(dates), possible == len(dates)),
                fixed_months_lower=guaranteed, fixed_months_upper=possible,
                causes=dict(Counter(z['cause'] for z in dates if z['cause'] != 'observed')),
            )
    return answer


def cost_sources(study, version, plan):
    source = plan['receipts']
    signed = study / source['quote_root'] / (source['source_cost_folder'] + version)
    require(not signed.resolve().is_relative_to(ROOT), 'Cost rows are private')
    cert = ore.validate(read(ROOT / source['source_cost_receipt']))
    event_report.validate(read(event_report.OUT))
    receipt = signed / 'audit.json'
    require(read(receipt) == cert, 'Same certificate as #408 and #409')
    name = source['source_cost_file']
    table = mapped(rows(signed / name, cert['local_sha256'][name]), 'month')
    direct = mapped(ore.panel(study, version), 'month')
    require(set(table) == set(direct), 'Complete frozen proxy calendar')
    logs = {}
    for month, row in table.items():
        if not row['sc'] or not row['mica']:
            continue
        logs[month] = tuple(float(row[k]) for k in ('sc', 'mica'))
        for k, value in zip(('sc', 'mica'), logs[month], strict=True):
            close(value, direct[month][k], 1.e-12)
    return logs, {'cost_receipt': digest(receipt), 'cost_rows': cert['local_sha256'][name]}


def model_receipts(base, family, plan):
    target = {k: base / plan['receipts'][k].format(family=family) for k in ('joint', 'dispatch')}
    require(all(not p.resolve().is_relative_to(ROOT) for p in target.values()),
            'Signed copies are private')
    receipt_files = {k + '_' + v: p / v / 'audit.json' for k, p in target.items() for v in ('A', 'B')}
    signed = {k: digest(p) for k, p in receipt_files.items()}
    with redirect_stdout(StringIO()):
        original = joint.compare(target['joint'], family)
        dispatch.compare(target['dispatch'], target['joint'], family)
    wedges = read(receipt_files['dispatch_A'])['cases']
    require(signed == {k: digest(p) for k, p in receipt_files.items()},
            'Signed source copies unchanged')
    return original, wedges, signed


def calendar_inputs(study, base, family, dest, archive):
    require(digest(DESIGN, True) == DESIGN_SHA, 'Frozen hindsight magnitude registration')
    plan = read(DESIGN)
    design = plan['dates']
    dates = [m for m in months(design['start'], design['end']) if m not in design['excluded']]
    require(dates == joint.DATES and len(dates) == design['count'] and relax.EPS == joint.EPS == EPS,
            'Use the exact #509 dates and #518 tolerance')
    base, dest = base.resolve(), dest.resolve()
    require(base == (study / plan['receipts']['base']).resolve() and dest != base and
            dest.is_relative_to(base) and not base.is_relative_to(ROOT), 'Private replay destination')
    require(family in joint.SOURCES and (archive is None) == (family == 489),
            'Use the selected signed archive family only')
    if archive is not None:
        require(not archive.resolve().is_relative_to(ROOT), 'Optional signed archive is private')
    files = list(dict.fromkeys([DESIGN, Path(__file__).resolve(), ore.OUT, event_report.OUT,
                               *event_report.FILES, *dispatch.inputs(family)]))
    return plan, dates, fingerprints(files)


def run(study, base, family, dest, version, archive=None):
    plan, dates, stamps = calendar_inputs(study, base, family, dest, archive)
    logs, cost = cost_sources(study, version, plan)
    model, reference, signed = model_receipts(base, family, plan)
    observed = joint.data.observations(study, version)
    require(sorted(observed) == dates, 'Same authorized survey window')
    closed = joint.cv.validate() if family == 495 else None
    cases = {}
    for case in model['cases']:
        ix, mode = case['ix'], case['mode']
        key = f'i{ix}_{mode}'
        t, info, source, indices, stamp = joint.cv.sol.inputs(study, base, version, ix, mode)
        original = next((z for z in closed['cases'] if (z['ix'], z['mode']) == (ix, mode)),
                        None) if closed else None
        series = {}
        for month in dates:
            branch_clock = joint.news.market.PRIOR[month]
            opening, = [m for m, item in info.items() if month in item['dates']]
            x, v, cause = joint.identify(t, opening, info[opening], original, family, archive,
                                         source, indices, stamp)
            signed_case = reference[key]
            if x is None:
                require(case['failed'][month] == signed_case['failed'][month] == cause,
                        'Preserve the signed branch failure cause')
                series[month] = {k: dict(cause='missing_dispatch', full='missing_dispatch',
                                         variable='missing_dispatch', inner=[], outer=[WHOLE],
                                         signed_cause=cause) for k in CLOCKS}
                continue
            ledger = case['model'][month]
            require(ledger['opening'] == opening, 'Use the exact signed parent and target dates')
            q = observed[month]['shared_axis']['q']
            support = joint.model.changes(t, x[0], v[0], x[1], v[1]).reshape(64, 2)
            joint.cv.rr.close(support, ledger['branches'], 1.e-12)
            estimate = relax.independent(t, x[0], v[0], x[1], v[1], q)
            metric = dispatch.metric(estimate, support)
            require(metric == signed_case['table'][month], 'Replay the original #518 edge receipt')
            geom, rate = edge_geometry(t, x, v, estimate['fixed_salt_child'])
            paths = interval_sets(geom, q, estimate['wedge'])
            series[month] = {
                'nominal_edge_wedge_intervals': [finite_interval(row['nominal']) for row in paths],
                'uncertain_physical_edges': sum(edge is None for edge in geom),
                'same': evaluate(paths, geom, rate, t.m.feed0, logs.get(month)),
                'lag': evaluate(paths, geom, rate, t.m.feed0, logs.get(branch_clock)),
            }
        cases[key] = series
        print('Replayed', family, version, key, flush=True)
    require(stamps == calendar_inputs(study, base, family, dest, archive)[2],
            'Replay source fingerprints unchanged')
    return finish(private_directory(dest / version), {
        'id': 525, 'family': family, 'version': version, 'sha256_lf': stamps,
        'source_sha256': {**cost, **signed}, 'cases': cases, 'summary': summarize(cases),
    }, {})


def compare(study, base, family, dest, archive=None):
    _, dates, stamps = calendar_inputs(study, base, family, dest, archive)
    a, b = [read(dest / version / 'audit.json') for version in ('A', 'B')]
    require(a.pop('version') == 'A' and b.pop('version') == 'B' and
            a == b and a['id'] == 525 and a['family'] == family and a['sha256_lf'] == stamps,
            'Both independent replay copies, original receipts, and exact private edge sets agree')
    require(all(list(series) == dates for series in a['cases'].values()) and
            a['summary'] == summarize(a['cases']), 'Aggregate coverage for the full signed calendar')
    return a['summary']


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('study', 'base', 'dest'):
        cli.add_argument('--' + key, type=Path, required=True)
    cli.add_argument('--archive', type=Path)
    cli.add_argument('--family', type=int, choices=joint.SOURCES, required=True)
    cli.add_argument('--version', choices=('A', 'B'))
    args = vars(cli.parse_args())
    if args['version']:
        run(**args)
    else:
        args.pop('version')
        print(json.dumps(compare(**args), indent=2))
