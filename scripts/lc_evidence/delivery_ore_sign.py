"""#520. Replay the signed ore and fixed-parent dispatch direction checks."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from datetime import date, timedelta
from io import StringIO
import json
from math import isfinite
from pathlib import Path

from . import delivery_capacity_joint as joint
from . import delivery_dispatch_check as dispatch
from . import live_relative_ore as ore
from . import live_relative_ore_clock as clock
from .record import (ROOT, digest, finish, fingerprints, mapped, months,
                     private_directory, read, require, rows)

DESIGN = ROOT / 'references/lc_evidence_delivery_ore_sign_20261226.json'
DESIGN_SHA = '928745ddf8b7365d128fe165d801a1174f108cccfc1a106c6832e57e1ae55e6d'
EPS = 1.e-8
SIGNS = {'higher': 1, 'lower': -1}
RECEIPTS = ('A', 'B')


def interval_sign(lo, hi):
    require(isfinite(lo) and isfinite(hi) and lo <= hi, 'Ordered finite endpoints')
    if lo > EPS:
        return 'higher'
    if hi < -EPS:
        return 'lower'
    return 'zero_in_interval'


def wedge_direction(table):
    counts = table['fixed_salt_child']['counts']
    wedge = table['wedge']
    mask, signed, lower = (wedge[k] for k in ('mask', 'signed', 'lower'))
    require(len(mask) == 8 and all(len(row) == 8 and all(type(v) is bool for v in row)
                                   for row in mask), 'Full physical edge mask')
    require(set(counts) <= {'compatible', 'separated', 'uncertain'} and
            all(type(n) is int and n >= 0 for n in counts.values()) and
            sum(counts.values()) == 64, 'All fixed-parent physical edges accounted for')
    n = sum(sum(row) for row in mask)
    require(counts.get('compatible', 0) == wedge['eligible'] == n == len(signed) == len(lower),
            'Signed brackets must cover every compatible edge')
    require(all(isfinite(s) and isfinite(l) and 0 <= l <= abs(s)
                for s, l in zip(signed, lower, strict=True)), 'Valid wedge endpoints')
    if counts.get('uncertain', 0):
        return 'uncertain_edge'
    if not n:
        return 'no_compatible_edge'
    if any(bound <= EPS for bound in lower):
        return 'zero_in_interval'
    signed_bounds = [(bound, value) if value > 0 else (value, -bound)
                     for value, bound in zip(signed, lower, strict=True)]
    lo = min(pair[0] for pair in signed_bounds)
    hi = max(pair[1] for pair in signed_bounds)
    direction = interval_sign(lo, hi)
    return direction if direction in SIGNS else 'mixed_edges'


def clock_window(row, label, month):
    first = date.fromisoformat(month + '-01')
    prior = (first - timedelta(days=1)).isoformat()[:7]
    require(row['month'] == month and row['previous'] == prior, 'Original adjacent calendar months')
    cutoff_fields = ('cutoff',) if label == 'calendar' else ('bulletin', 'quote')
    if not row['dates'] or any(not row[k] for k in cutoff_fields):
        return None, 'missing_window'
    if label == 'calendar':
        cutoff = first
        require(row['cutoff'] == cutoff.isoformat(), 'Registered first-day cutoff')
    else:
        announcement = date.fromisoformat(row['bulletin'])
        quote = date.fromisoformat(row['quote'])
        require(quote.isoformat()[:7] == month, 'Original target-month quote cutoff')
        cutoff = min(announcement, quote)
    window = tuple(date.fromisoformat(value) for value in row['dates'].split('|'))
    require(len(window) == 10 and tuple(sorted(set(window))) == window and window[-1] < cutoff,
            'Ten unique common dates strictly before the registered cutoff')
    require(row['left'] == window[0].isoformat()[:7] and row['right'] == window[-1].isoformat()[:7],
            'Original window attribution')
    if not row['ore_change']:
        return window, 'missing_signal'
    change = float(row['ore_change'])
    require(isfinite(change), 'Finite anchored ore quote contrast')
    sign = 'higher' if change > ore.EPS else 'lower' if change < -ore.EPS else 'zero_signal'
    return window, sign


def agreement(left, right):
    if left not in SIGNS or right not in SIGNS:
        return 'unavailable'
    return 'same' if left == right else 'opposite'


def counts(items):
    return dict(sorted(Counter(items).items()))


def scores(signals, wedges, baselines):
    shared = [(s, w, q) for s, w, q in zip(signals, wedges, baselines, strict=True)
              if s in SIGNS and w in SIGNS and q in SIGNS]
    return {
        'wedge': counts(agreement(s, w) for s, w in zip(signals, wedges, strict=True)),
        'inverse_q': counts(agreement(s, q) for s, q in zip(signals, baselines, strict=True)),
        'same_sample': {
            'n': len(shared),
            'wedge': counts(agreement(s, w) for s, w, _ in shared),
            'inverse_q': counts(agreement(s, q) for s, _, q in shared),
        },
    }


def summarize(clocks, directions, baseline):
    dates = tuple(baseline)
    policies = {}
    signals = {key: [data.get(month, (None, 'missing_window'))[1] for month in dates]
               for key, data in clocks.items()}
    for policy, series in directions.items():
        require(tuple(series) == dates, 'Keep all registered dates for every rule')
        policies[policy] = list(series.values())
    consensus = []
    for values in zip(*policies.values(), strict=True):
        signed = set(values) & SIGNS.keys()
        if len(signed) > 1:
            consensus.append('disagreeing_policies')
        elif any(v not in SIGNS for v in values):
            consensus.append('unresolved_policy')
        else:
            consensus.append(values[0])
    q = list(baseline.values())

    def scope(wedges):
        return {
            'n': len(dates),
            'wedge_direction': counts(wedges),
            'wedge_vs_inverse_q': counts(agreement(w, v) for w, v in zip(wedges, q, strict=True)),
            'clocks': {k: scores(seq, wedges, q) for k, seq in signals.items()},
        }

    calendar, announcement = (clocks[k] for k in ('calendar', 'announcement'))
    overlap = set(calendar) & set(announcement)
    same_window = {m for m in overlap if calendar[m][0] is not None and
                   calendar[m][0] == announcement[m][0]}
    for month in same_window:
        a, b = calendar[month][1], announcement[month][1]
        require(a == b or 'missing_signal' in (a, b), 'Same observations imply same sign')
    observed_windows = {window for data in clocks.values() for window, _ in data.values()
                        if window is not None}
    observed_dates = {m for data in clocks.values() for m, (window, _) in data.items()
                      if window is not None}
    return {
        'target_months': len(dates),
        'available_unique_target_months': len(observed_dates),
        'distinct_quote_windows': len(observed_windows),
        'same_window_both_clocks': len(same_window),
        'clock_status': {k: counts('signed' if x in SIGNS else x for x in seq)
                         for k, seq in signals.items()},
        'inverse_q_direction': counts(q),
        'per_rule': {k: scope(w) for k, w in policies.items()},
        'unique_target_months': scope(consensus),
    }


def signed_quotes(study, design, target_months):
    configuration = design['receipts']
    groups = {}
    exact = {}
    hashes = {}
    for label, verification in (('calendar', clock.validate), ('announcement', ore.validate)):
        source = configuration[label]
        receipt_path = ROOT / source['receipt']
        receipt = verification(read(receipt_path))
        copies = []
        for version in RECEIPTS:
            archive = study / configuration['quote_root'] / (source['folder'] + version)
            require(not archive.resolve().is_relative_to(ROOT), 'Quote copies must stay private')
            require(read(archive / 'audit.json') == receipt, 'Matched public quote receipt')
            table = rows(archive / source['file'], receipt['local_sha256'][source['file']])
            require(len(table) == receipt['rows'], 'Full signed quote table')
            copies.append(mapped([r for r in table if r['offset'] == source['offset']], 'month'))
            hashes[f'{label}_{version}_audit'] = digest(archive / 'audit.json')
            hashes[f'{label}_{version}_table'] = receipt['local_sha256'][source['file']]
        a, b = copies
        require(a == b, 'Independent quote copies agree')
        exact[label] = {m: a[m] for m in target_months if m in a}
        groups[label] = {m: clock_window(r, label, m) for m, r in exact[label].items()}
    return groups, exact, hashes


def inverse_q(study, target_months, exact):
    a, b = [joint.data.observations(study, version) for version in RECEIPTS]
    require(a == b and sorted(a) == list(target_months), 'Signed observations cover the exact window')
    baseline = {}
    for month in target_months:
        start, end = a[month]['shared_axis']['q']
        for table in exact.values():
            if month in table:
                value = float(table[month]['relative_q'])
                require(isfinite(value) and start - EPS <= value <= end + EPS,
                        'The direct survey point belongs to the common relative q interval')
        baseline[month] = interval_sign(-end, -start)
    return baseline


def signed_dispatch(base, design, family, target_months):
    receipts = design['receipts']
    sources = {key: base / receipts[key].format(family=family) for key in ('joint', 'dispatch')}
    require(all(not p.resolve().is_relative_to(ROOT) for p in sources.values()),
            'Production records must stay private')
    paths = {f'{key}_{version}': path / version / 'audit.json'
             for key, path in sources.items() for version in RECEIPTS}
    stamps = {key: digest(path) for key, path in paths.items()}
    with redirect_stdout(StringIO()):
        model = joint.compare(sources['joint'], family)
        report = dispatch.compare(sources['dispatch'], sources['joint'], family)
    raw = read(paths['dispatch_A'])['cases']
    rules = [f"i{case['ix']}_{case['mode']}" for case in model['cases']]
    require(rules == list(raw) == list(report['designs']), 'Identical registered rule order')
    labels = {}
    for rule, case in zip(rules, model['cases'], strict=True):
        z = raw[rule]
        require(z['failed'] == case['failed'] and sorted(z['table']) == sorted(case['model'])
                and sorted([*z['failed'], *z['table']]) == list(target_months),
                'Complete #509 and #518 calendar, including the missing model dates')
        labels[rule] = {m: wedge_direction(z['table'][m]) if m in z['table'] else 'missing_dispatch'
                        for m in target_months}
    require(stamps == {key: digest(path) for key, path in paths.items()}, 'Sources unchanged during replay')
    return labels, stamps


def run(study, base, family, dest):
    require(digest(DESIGN, True) == DESIGN_SHA, 'Frozen post-review registration')
    plan = read(DESIGN)
    setup = plan['dates']
    target_months = tuple(m for m in months(setup['start'], setup['end']) if m not in setup['excluded'])
    require(len(target_months) == setup['count'] == 10 and list(target_months) == joint.DATES,
            'Exact registered production window')
    require(family in joint.SOURCES and joint.EPS == dispatch.relax.EPS == EPS,
            'One signed family and common interval tolerance')
    base, dest = base.resolve(), dest.resolve()
    require(base == (study / plan['receipts']['base']).resolve() and
            dest != base and dest.is_relative_to(base) and not base.is_relative_to(ROOT),
            'Use a fresh directory under the authorized private study base')
    require(not dest.exists() or not any(dest.iterdir()), 'Use a fresh output directory')
    files = [DESIGN, Path(__file__).resolve(), ore.OUT, clock.OUT, *dispatch.inputs(family)]
    before = fingerprints(files)
    clocks, exact, ore_receipts = signed_quotes(study, plan, target_months)
    wedges, dispatch_receipts = signed_dispatch(base, plan, family, target_months)
    baseline = inverse_q(study, target_months, exact)
    summary = summarize(clocks, wedges, baseline)
    require(before == fingerprints(files), 'Replay source fingerprints are unchanged')
    return finish(private_directory(dest), {
        'id': plan['id'],
        'family': family,
        'sha256_lf': before,
        'source_sha256': {**ore_receipts, **dispatch_receipts},
        'summary': summary,
    }, {})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('study', 'base', 'dest'):
        cli.add_argument('--' + key, type=Path, required=True)
    cli.add_argument('--family', type=int, choices=joint.SOURCES, required=True)
    print(json.dumps(run(**vars(cli.parse_args()))['summary'], indent=2))
