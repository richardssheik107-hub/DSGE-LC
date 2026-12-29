"""#802. Two-sided order bounds on the signed #800 same-price addresses."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_commit_inputs as inputs, dispatch_commit_resources as resource,
               dispatch_pool_ceiling as cap, dispatch_pool_summary as prior)
from .record import ROOT, digest, fingerprints, read, require

gate, old = prior.gate, prior.old
REG = ROOT/'references/lc_evidence_dispatch_pool_bounds_20261229.json'
PUBLIC = ROOT/'docs/validation'/REG.name
FILES = list(dict.fromkeys([*prior.FILES, prior.PUBLIC, *inputs.FILES, *resource.FILES,
                            *cap.FILES, REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_pool_bounds.py']))
BREAKS = ('2024-11', '2025-02')
COLUMNS = ('total', 'growth', 'old', 'pool', 'both', 'lost', 'new',
           'pool_upper', 'new_upper', 'pool_joint', 'new_joint',
           'new_positive', 'new_negative', 'new_within')
SIGNS = ('negative', 'within', 'positive')
FILTERS = ('upper_out', 'lower_out', 'floor_out', 'either_out', 'conflict')
GROUPS = ('all', 'expansion', 'other', 'rising', 'rising_expansion', 'rising_other')


def signature():
    spec = read(REG)
    require(spec['id'] == 802 and tuple(spec['breaks']) == BREAKS and
            spec['roster'] == dict(windows=20, parents=216, branches=72, addresses=13824, growth=6343)
            and spec['precision'] == dict(identity=cap.CHECK, euler=cap.pool.order.TOL,
                                          physical=gate.EPS, log=.01), 'Registered cohort and precision')
    return old.canonical(fingerprints(FILES))


def groups(day, rising):
    year, month = map(int, day.split('-'))
    later = f'{year+month//12:04d}-{month%12+1:02d}'
    flag = 'expansion' if day in BREAKS or later in BREAKS else 'other'
    return ('all', flag, 'rising', 'rising_'+flag) if day in rising else ('all', flag)


def classify(o, c):
    """Both comparisons use the same raw-and-scaled acceptance tolerance."""
    t = o['tol']
    require(t == c['tol'] and t > 0. and
            np.isfinite([o['pooled'], o['tight'], c['lower'], c['lower_floor'], t]).all()
            and c['lower'] <= c['lower_floor']+cap.CHECK
            and c['lower'] <= o['pooled']+cap.CHECK, 'Nested envelopes and original flow')
    up = o['tight'] < -t
    low = c['lower'] > t
    tight = c['lower_floor'] > t
    sign = 'negative' if o['pooled'] < -t else 'positive' if o['pooled'] > t else 'within'
    return dict(sign=sign, upper_out=up, lower_out=low, floor_out=tight,
                either_out=up or tight, conflict=c['floor_conflicts'] > 0)


def count_parent(tag, rows):
    """An ineligible address remains in total, with neither resource label."""
    require(len(rows) == 64, 'Complete pair of sibling layers')
    counts = dict.fromkeys(COLUMNS, 0)
    counts['total'] = 64
    for item in rows:
        if item is None:
            continue
        a, b = item
        require(type(a) is bool and type(b) is bool, 'Same-address comparison indicators')
        gain = b and not a
        counts['growth'] += 1
        counts['old'] += a
        counts['pool'] += b
        counts['both'] += a and b
        counts['lost'] += a and not b
        counts['new'] += gain
        if not tag['upper_out']:
            counts['pool_upper'] += b
            counts['new_upper'] += gain
        if not tag['either_out']:
            counts['pool_joint'] += b
            counts['new_joint'] += gain
        counts['new_'+tag['sign']] += gain
    return counts


def tally(records):
    """Aggregate parent diagnostics and three distinct units of address coverage."""
    num = {unit: dict.fromkeys(COLUMNS, 0) for unit in ('addresses', 'parents', 'windows')}
    order = dict.fromkeys((*SIGNS, *FILTERS), 0)
    for entries in records.values():
        any_hit = dict.fromkeys(COLUMNS, False)
        for entry in entries:
            tag = classify(entry['order'], entry['bounds'])
            order[tag['sign']] += 1
            for k in FILTERS:
                order[k] += tag[k]
            counts = count_parent(tag, entry['addresses'])
            for k, n in counts.items():
                num['addresses'][k] += n
                num['parents'][k] += n > 0
                any_hit[k] |= n > 0
        for k, hit in any_hit.items():
            num['windows'][k] += hit
    return dict(**num, order=order)


def references(lab, edition):
    """Read signed decisions and the original LP tapes, without rerunning any LP."""
    ref, earlier = read(prior.PUBLIC), read(gate.earlier.PUBLIC)
    prior.verify(ref)
    gate.earlier.verify(earlier)
    old_file = lab/gate.check.FOLDER/'paired.json'
    folder = lab/gate.FOLDER
    shared = folder/'comparison.json'
    require(digest(old_file) == earlier['archive'] and digest(shared) == ref['archive'],
            'Signed #795 and #800 address archives')
    data, paired = read(old_file), read(shared)
    flags, ledger, stamp, status = prior.gather(folder, edition, gate.signature())
    require(stamp == paired['files'][edition] and status == ref['solver'][edition]
            and set(paired['pairs']) == set(flags) and prior.report(list(ledger.values())) == ref['bounds']
            and ref['bounds']['required'] == 216*72, 'All original resource and order checks')
    for lane in range(8):
        name = edition+str(lane)
        path = old_file.parent/(name+'.json')
        require(digest(path) == data['files'][name]
                and digest(path.with_suffix('.npz')) == read(path)['proof'], 'Signed #795 lane')
    return data['addresses'], paired['pairs'], ledger, flags


def calculate(lab, edition):
    prices, shared, ledger, flags = references(lab, edition)
    seen, records = set(), {}
    upstream = zip(inputs.load(lab, edition), inputs.pairs.load(lab, edition),
                   resource.load(lab, edition), strict=True)
    for (day, raw), (second_day, plan), (third_day, levels) in upstream:
        n = len(raw['Q'])
        require(day == second_day == third_day and len(prices[day]) == n*64
                and all(np.array_equal(raw[k], levels[k]) for k in inputs.ADDRESS),
                'Exact parent order across #758, #789 and #793')
        entries = []
        for i in range(n):
            z, r = old.item(raw, i), old.item(levels, i)
            first, second = (old.item(plan[k], i) for k in ('first', 'second'))
            floor, info = gate.ordered(r, z, first, second)
            key = f'{day}_{i}'
            require(info == ledger[key] and info['required'] == 72
                    and info['order']['available_zero'] == 0, 'Reproduced original interior screen')
            order = info['order']
            bound = cap.ceiling(z, first, second, floor[:8])
            tag = classify(order, bound)
            addresses = []
            for offset, price in enumerate(prices[day][64*i:64*(i+1)]):
                s, t = divmod(offset, 8)
                code = f'{key}_{s}_{t}'
                if price[1] is None:
                    require(code not in flags, 'Retain original physical growth exclusions')
                    addresses.append(None)
                    continue
                original, pooled = price[1][0][2], flags[code]
                require(code not in seen and shared[code] == [original, pooled, not tag['upper_out']],
                        'Frozen prices, same parent and same realized children')
                seen.add(code)
                addresses.append([original, pooled])
            entries.append(dict(pair=int(z['pair']), parent=int(z['parent']), order=order,
                                bounds=bound, addresses=addresses))
        records[day] = entries
    require(tuple(records) == old.DAYS and seen == set(flags) and len(seen) == 6343
            and sum(map(len, records.values())) == len(ledger) == 216, 'Full calendar and comparisons')
    return records


def aggregate(windows, days):
    return {kind: {k: sum(windows[d][kind][k] for d in days) for k in cols}
            for kind, cols in [('addresses', COLUMNS), ('parents', COLUMNS), ('windows', COLUMNS),
                               ('order', (*SIGNS, *FILTERS))]}


def grouped(windows):
    rising = read(old.cap.PUBLIC)['accumulation']
    return {k: aggregate(windows, [d for d in old.DAYS if k in groups(d, rising)]) for k in GROUPS}


def release(records, source, archive):
    entries = [r['bounds'] for v in records.values() for r in v]
    windows = {d: tally({d: rows}) for d, rows in records.items()}
    peak = max(r['error'] for r in entries)
    ranges = {k: [min(v), float(np.median(v)), max(v)] for k in ('lower', 'lower_floor', 'tol')
              for v in [[r[k] for r in entries]]}
    return dict(id=802, source=source, archive=archive, peak=peak, ranges=ranges,
                windows=windows, groups=grouped(windows))


def verify(report):
    ref = read(prior.PUBLIC)
    prior.verify(ref)
    require(set(report) == {'id', 'source', 'archive', 'peak', 'ranges', 'windows', 'groups'}
            and report['id'] == 802 and report['source'] == signature()
            and len(bytes.fromhex(report['archive'])) == 32 and 0. <= report['peak'] <= cap.CHECK,
            'Signed aggregate and independent order checks')
    windows = report['windows']
    require(tuple(windows) == old.DAYS and report['groups'] == grouped(windows),
            'All calendar groups add up')
    for d, row in windows.items():
        a, p, w, o = (row[key] for key in ('addresses', 'parents', 'windows', 'order'))
        n = 64 if d == '2026-03' else 8
        require(len(row) == 4 and set(o) == set((*SIGNS, *FILTERS))
                and all(set(v) == set(COLUMNS) for v in (a, p, w))
                and all(type(x) is int and x >= 0 for v in row.values() for x in v.values())
                and p['total'] == n and a['total'] == n*64
                and all(w[k] == int(a[k] > 0) and w[k] <= p[k] <= min(n, a[k])
                        and a[k] <= 64*p[k] for k in COLUMNS),
                'Coverage counts at distinct address, parent and window levels')
        require(sum(o[k] for k in SIGNS) == n and o['conflict'] <= n
                and o['lower_out'] <= o['floor_out'] <= o['either_out'] <= n
                and o['upper_out'] <= o['either_out'] <= o['upper_out']+o['floor_out'],
                'Original signs and two-sided residual intervals')
        require([a[k] for k in ('growth', 'old', 'pool', 'both', 'lost', 'new',
                                 'pool_upper', 'new_upper')] == ref['windows'][d]
                and sum(a['new_'+k] for k in SIGNS) == a['new'],
                'Same #800 masks and new price-fixed rows')
        for v in (a, p, w):
            require(v['new_joint'] <= v['pool_joint'] <= v['pool_upper'] <= v['pool']
                    and v['new_joint'] <= v['new_upper'] <= v['new'] <= v['pool']
                    and v['new_upper'] <= v['pool_upper'] and v['old'] <= v['growth']
                    and v['pool'] <= v['growth'] <= v['total'], 'Nested intersections')
        require(a['new_upper']-a['new_joint'] <= a['pool_upper']-a['pool_joint']
                and p['pool_joint'] <= n-o['either_out'] and
                p['new'] == sum(p['new_'+k] for k in SIGNS), 'Orders owned by the same parents')
    for group, field in [('all', 'bounds'), ('rising', 'rising_bounds')]:
        o, b = report['groups'][group]['order'], ref[field]
        require(o['negative'] == b['negative'] and o['within'] == b['pooled_D']
                and o['upper_out'] == b['rejected']['tight']
                and b['required'] == 72*b['parents'], 'Signed original procurement results')
    bands = report['ranges']
    require(set(bands) == {'lower', 'lower_floor', 'tol'} and bands['tol'][0] > 0.
            and all(len(v) == 3 and np.isfinite(v).all() and v[0] <= v[1] <= v[2]
                    for v in bands.values())
            and all(x <= y+cap.CHECK for x, y in zip(bands['lower'], bands['lower_floor'])),
            'Monotone min, median and max')
    return old.canonical(report)


def run(lab, edition, publish=False):
    lab = Path(lab).resolve()
    path = lab/'bounds802'
    require(lab.is_dir() and path.resolve() == path and not lab.is_relative_to(ROOT)
            and edition in ('A', 'B') and (not publish or edition == 'B'), 'Private A/B workflow')
    source = signature()
    records = calculate(lab, edition)
    path.mkdir(exist_ok=True)
    detail = path/f'details{edition}.json'
    old.store(detail, dict(source=source, records=records))
    report = release(records, source, digest(detail))
    stamp = verify(report)
    old.store(path/f'summary{edition}.json', report)
    if edition == 'B':
        require(digest(path/'detailsA.json') == report['archive']
                and digest(path/'summaryA.json') == digest(path/'summaryB.json'),
                'A and B agree on every parent and address')
    if publish:
        old.store(PUBLIC, report)
    elif PUBLIC.exists():
        require(read(PUBLIC) == report, 'Existing public aggregate agrees')
    return stamp


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--lab', type=Path)
    cli.add_argument('--edition', choices=('A', 'B'))
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    require(bool(args.lab) == bool(args.edition) and (not args.publish or args.edition == 'B'),
            'Use both private arguments; publish only with B')
    print(run(args.lab, args.edition, args.publish) if args.lab else verify(read(PUBLIC)))
