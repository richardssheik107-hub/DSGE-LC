"""#896. Five conditional scoring directions on frozen market histories."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from . import (dispatch_forecast_inputs as forecast, dispatch_industry_opening_review as prior,
               dispatch_industry_roll_news as roll, dispatch_industry_spot_leg as spot)
from .dispatch_industry_basis import canonical, seal
from .record import ROOT, VERIFY, digest, fingerprints, read, require

REG = ROOT / 'references/lc_evidence_dispatch_hours_marks_20261230.json'
PUBLIC = VERIFY / REG.name
FILES = list(dict.fromkeys([
    *prior.FILES, *roll.FILES, *spot.FILES, prior.PUBLIC, roll.PUBLIC, spot.PUBLIC,
    REG, Path(__file__).resolve(), ROOT / 'tests/test_lc_dispatch_hours_marks.py',
]))
NAMES = ('spot', 'basis', 'slope', 'output', 'stock')
MARKS = ('close', 'settle')
TARGETS = {'pressure': '2026-01', 'control': '2025-10'}
EDGES = ('frozen_prior', 'observed_prior')
SIDES = ('up', 'down', 'either')
ALL = tuple(range(len(NAMES)))
SUBSETS = tuple(s for n in range(len(ALL) + 1) for s in combinations(ALL, n))
BAND = .01
EPS = 1.e-10

# Rows follow #873, columns are the five separately adjustable current directions.
MAP = np.array([[1, 0, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1],
                [0, 1, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 0, 0]], float)
ANCHOR = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [-1, 0], [-1, -1]], float)


def signatures():
    plan = read(REG)
    require(plan['id'] == 896 and tuple(plan['directions']) == NAMES and tuple(plan['marks']) == MARKS
            and plan['band'] == BAND and plan['sign_tolerance'] == EPS
            and all(plan['sample'][label] == target for label, target in TARGETS.items()),
            'Fixed #896 design')
    require(shape_rank() == (5, 6), 'Conditional and unrestricted pricing ranks')
    return canonical(fingerprints(FILES))


def shape_rank():
    return (int(np.linalg.matrix_rank(MAP)),
            int(np.linalg.matrix_rank(np.column_stack((MAP, ANCHOR[:, 0])))))


def same(a, b, why):
    np.testing.assert_allclose(a, b, rtol=0., atol=EPS, err_msg=why)


def monetary(first, last):
    """Use the available prior/target books, not an additional clearing equilibrium."""
    require(first.ndim == last.ndim == 2 and first.shape == (len(last), 4) and last.shape[1] == 3
            and np.isfinite(first).all() and np.isfinite(last).all()
            and min(first.min(), last.min()) > 0., 'Positive aligned dated quotes')
    p, f, h, j = np.log(first).T
    q, g, i = np.log(last).T
    return {'a0': h - p, 's0': j - h, 'slope': i - g, 'basis0': f - p, 'carry': h - f,
            'spot': q - p, 'basis': g - q, 'leg1': g - h, 'leg2': i - j, 'roll': g - f}


def coordinates(scores, price):
    x = np.column_stack((scores[:, 0], scores[:, 3], price['slope'], scores[:, 1:3]))
    base = np.column_stack((price['a0'], price['s0']))
    same(x @ MAP.T + base @ ANCHOR.T, scores, 'Six original coordinates from two dated pricing anchors')
    same(price['spot'], scores[:, 0], 'Real spot changes')
    same(price['basis'], scores[:, 3], 'End-month scoring-date basis')
    same(price['roll'], price['carry'] + scores[:, 4], 'No extra information in rolling sum')
    same(price['a0'], price['basis0'] + price['carry'], 'Previous H/P includes the prior roll carry')
    return x


def box(actual):
    """Original four signs with their 0.01 bands, in the closed necessary envelope."""
    lo, hi = actual - BAND, actual + BAND
    side = spot.sign(actual)
    lo = np.maximum(lo, np.where(side > 0, EPS, np.where(side == 0, -EPS, -np.inf)))
    hi = np.minimum(hi, np.where(side < 0, -EPS, np.where(side == 0, EPS, np.inf)))
    return lo, hi


def screen(ind, anchor, actual, free, method='level', project=False):
    """Identify one-address solutions without estimating prices or policies."""
    a0, s0 = anchor
    signed_indices = [0, 3, 1, 2]
    goal = actual[signed_indices]
    values = ind[:, [0, 1, 3, 4]]
    lo, hi = box(goal)
    move = np.array([i in free for i in (0, 1, 3, 4)])
    inside = (spot.sign(values) == spot.sign(goal)) & (abs(values - goal) <= BAND)
    fixed_ok = (inside | move).all(axis=1)
    low = np.where(move, lo, values)
    high = np.where(move, hi, values)
    l1, u1 = actual[4] - BAND, actual[4] + BAND
    if 2 not in free:
        l1 = np.maximum(l1, actual[5] - BAND - (ind[:, 2] - s0))
        u1 = np.minimum(u1, actual[5] + BAND - (ind[:, 2] - s0))
    rlo = np.maximum(l1, low[:, 0] + low[:, 1] - a0)
    rhi = np.minimum(u1, high[:, 0] + high[:, 1] - a0)
    if method == 'level':
        kept = fixed_ok & (rlo <= rhi + EPS)
    elif method == 'spot':
        min_p = np.maximum(low[:, 0], l1 + a0 - high[:, 1])
        max_p = np.minimum(high[:, 0], u1 + a0 - low[:, 1])
        kept = fixed_ok & (l1 <= u1 + EPS) & (min_p <= max_p + EPS)
    else:
        raise ValueError('Unknown elimination order')
    if not project:
        return kept
    lower = np.column_stack((np.maximum(low[:, 0], rlo + a0 - high[:, 1]),
                             np.maximum(low[:, 1], rlo + a0 - high[:, 0]),
                             actual[5] - BAND - rhi + s0, low[:, 2], low[:, 3]))
    upper = np.column_stack((np.minimum(high[:, 0], rhi + a0 - low[:, 1]),
                             np.minimum(high[:, 1], rhi + a0 - low[:, 0]),
                             actual[5] + BAND - rlo + s0, high[:, 2], high[:, 3]))
    if 2 not in free:
        lower[:, 2] = upper[:, 2] = ind[:, 2]
    require((lower[kept] <= upper[kept] + EPS).all(), 'Projected feasible current intervals')
    return kept, lower, upper


def group(ind, anchor, actual, method):
    masks = {s: screen(ind, anchor, actual, s, method) for s in SUBSETS}
    feasible = [s for s in SUBSETS if masks[s].any()]
    minimal = [list(s) for s in feasible
               if all(not masks[tuple(i for i in s if i != j)].any() for j in s)]
    required = [NAMES[i] for i in ALL if feasible and not masks[tuple(j for j in ALL if i != j)].any()]
    okay, small, big = screen(ind, anchor, actual, ALL, method, project=True)
    directions = {}
    if okay.any():
        small, big = (small - ind)[okay], (big - ind)[okay]
        directions = {k: ('up' if small[:, j].min() > EPS else
                          'down' if big[:, j].max() < -EPS else 'either')
                      for j, k in enumerate(NAMES)}
    return {
        'unchanged': int(masks[()].sum()), 'price_only': int(masks[(0, 1, 2)].sum()),
        'all_free': int(masks[ALL].sum()), 'minimum': len(feasible[0]) if feasible else None,
        'minimal': minimal, 'required': required, 'directions': directions,
        'mask_sha256': canonical([np.packbits(masks[s]).tobytes().hex() for s in SUBSETS]),
    }, masks[()]


def archive(lab, edition):
    """Read the signed #825, #859 and #873 observations without rescoring old runs."""
    envelope = read(roll.PUBLIC)
    roll.verify(envelope)
    spot.verify(read(spot.PUBLIC))
    roll.clock.finance.verify(read(roll.clock.finance.PUBLIC))
    raw = roll.env.k.private(lab) / f'roll_news{edition}.json'
    truth = lab / '夜间_20261229' / '同码现货' / f'rows{edition}.json'
    quotes = roll.clock.finance.basis.folder(lab) / f'finance{edition}.json'
    require(digest(raw) == envelope['private'] and digest(truth) == read(spot.PUBLIC)['private']
            and digest(quotes) == read(roll.clock.finance.PUBLIC)['private'], 'Signed mark inputs')
    m, r, strip = (read(x) for x in (truth, raw, quotes))
    core, _, _, upstream = forecast._market_rows(lab.parent.parent, edition)
    d10 = {x['month']: x for x in strip['levels']['10']}
    require(tuple(m) == spot.c.DATES and len(m) == 22, 'Original ordered 22 targets')
    observations = {}
    for day, item in m.items():
        prev = roll.clock.strip.src.src.shift(day, -1)
        a, b = d10[prev], d10[day]
        require((a['day'], b['day']) == (core[prev]['day'], core[day]['day'])
                and [x['code'] for x in a['legs'][1:]] == [x['code'] for x in b['legs'][:2]],
                'Common day, same expiry for both marks')
        observations[day] = {}
        for mark in MARKS:
            leg = roll.quoted(a, b, mark)
            require(leg == r[f'10_{mark}']['pairs'][prev] and all(x is None for x in leg['missing']),
                    'Original quotation quality and #859 identities')
            first = [float(core[prev]['spot']), *(v[mark] for v in a['legs'])]
            last = [float(core[day]['spot']), *(v[mark] for v in b['legs'][:2])]
            first = np.array([first]) / float(core[prev]['cpi'])
            last = np.array([last]) / float(core[day]['cpi'])
            q = monetary(first, last)
            y = np.asarray(item['actual'][mark], float)
            coordinates(y[None, :], q)
            same(q['carry'], leg['carry'], 'Correct prior roll')
            same(q['slope'] - q['s0'], leg['shape'], 'Correct curve move')
            observations[day][mark] = y, (float(q['a0'][0]), float(q['s0'][0]))
    return m, observations, [digest(raw), digest(truth), digest(quotes), upstream]


def original(lab, edition, market):
    book = roll.book
    near = book.ref.private(lab) / 'calendar' / f'{edition}.npz'
    far = spot.c.issue.basis.folder(lab) / f'third{edition}.npz'
    require(digest(near) == read(book.PUBLIC)['private']
            and digest(far) == read(spot.c.issue.PUBLIC)['private'], 'Original #819 and #828 valuation books')
    with np.load(near, allow_pickle=False) as n, np.load(far, allow_pickle=False) as m:
        layer, third = n['book'], m['J']
    fields = [book.rows.BOOK.index(k) for k in ('P', 'F', 'H')]
    result = {}
    for i, (d, item) in enumerate(market.items()):
        left, right = ((slice(1, 9), slice(9, 73)) if d == '2026-03' else
                       (slice(0, 1), slice(1, 9)))
        poses = slice(i * 8, (i + 1) * 8)
        start = layer[poses, :, left, :][:, :, :, fields]
        end = layer[poses, :, right, :][:, :, :, fields]
        start = np.concatenate((start, third[poses, :, left, None]), axis=-1)
        same(start[:, 0], start[:, 1], 'Both prior collateral signs')
        same(end[:, 0], end[:, 1], 'Both target collateral signs')
        p = monetary(np.repeat(start[:, 0].reshape(-1, 4), 8, axis=0), end[:, 0].reshape(-1, 3))
        x = np.asarray(item['model'], float)
        same(x[:, 4:], np.column_stack((p['leg1'], p['leg2'])), 'Exact original two same-code moves')
        result[d] = coordinates(x, p), (p['a0'], p['s0']), x
    require(sum(len(x[0]) for x in result.values()) == 1856, 'All 1856 ordered branch addresses')
    return result, [digest(near), digest(far)]


def single_row(lab):
    signed = read(prior.PUBLIC)
    prior.verify(signed)
    run = prior.run
    code = run.signature()
    result, stamps = {}, []
    for day in run.NEW + run.OLD:
        records = [run.sealed(lab, day, j, code) for j in range(8)]
        stamps.extend(h for _, h in records)
        if day not in TARGETS.values():
            continue
        opens, exits, data = [], [], []
        for record, _ in records:
            note = record['check']
            require(record['numerical'] and note['support'] and len(note['books']) == 2,
                    'Both signs and full #875 receipt')
            first, second = note['books']
            require(first['passed'] and second['passed'] and first['j'] == second['j'] == 1,
                    'The two pre-registered ordinary target depths')
            for where, fields in [('opening', ('P', 'F', 'H', 'J')), ('exit', ('P', 'F', 'H'))]:
                for k in fields:
                    same(first[where][k], second[where][k], 'Both #875 book versions')
            opens.append(np.repeat(np.column_stack([first['opening'][z] for z in ('P', 'F', 'H', 'J')]), 8, axis=0))
            exits.append(np.column_stack([first['exit'][z] for z in ('P', 'F', 'H')]))
            data.append(np.asarray(note['values'], float)[:, [0, 1, 2, 3, 8, 9]])
        q = monetary(np.concatenate(opens), np.concatenate(exits))
        x = np.concatenate(data)
        same(x[:, 4:], np.column_stack((q['leg1'], q['leg2'])), 'Signed quote-only legs')
        result[day] = coordinates(x, q), (q['a0'], q['s0']), x
    require(prior.curve.basis.canonical(stamps) == signed['seals']
            and set(result) == set(TARGETS.values()) and all(len(x[0]) == 64 for x in result.values()),
            'Both #875 complete cases and unchanged archive roster')
    return result, signed['seals']


def examine(panels, observations, method):
    result = {}
    for d, (ind, old, scores) in panels.items():
        result[d] = {}
        for mark, (actual, fixed) in observations[d].items():
            frozen, retained = group(ind, old, actual, method)
            observe, _ = group(ind, fixed, actual, method)
            require(np.array_equal(retained, spot.masks(actual, scores)['raw_close']),
                    'Zero adjustment reproduces the original six-way test')
            lo, hi = box(actual[[0, 3]])
            allowed = (lo.sum() - actual[4] - BAND, hi.sum() - actual[4] + BAND)
            a0 = old[0]
            count = ((a0 >= allowed[0] - EPS) & (a0 <= allowed[1] + EPS)).sum()
            require(count == frozen['all_free'], 'Frozen-prior necessary interval checked separately')
            veto = ('over' if a0.min() > allowed[1] + EPS else
                    'under' if a0.max() < allowed[0] - EPS else 'mixed' if not count else None)
            result[d][mark] = {'frozen_prior': frozen, 'observed_prior': observe, 'anchor_veto': veto}
    return result


def summarize(detail):
    whole, checks = detail['original'], detail['quote_only']
    markets = {}
    cases = {}
    for mark in MARKS:
        markets[mark] = {}
        cases[mark] = {}
        for kind in EDGES:
            selected = [r[mark][kind] for r in whole.values()]
            veto = [r[mark]['anchor_veto'] for r in whole.values()] if kind == 'frozen_prior' else [None] * len(whole)
            markets[mark][kind] = {
                'excluded': sum(x['minimum'] is None for x in selected),
                'min_directions': [sum(x['minimum'] == i for x in selected) for i in range(6)],
                'price_only': sum(x['price_only'] > 0 for x in selected),
                'required': {k: sum(k in x['required'] for x in selected) for k in NAMES},
                'anchor_veto': {k: veto.count(k) for k in ('over', 'under', 'mixed')},
            }
        for label, day in TARGETS.items():
            a = checks[day][mark]
            b = whole[day][mark]
            cases[mark][label] = {}
            for name, arm in (('quote_only', a), ('historical', b)):
                cases[mark][label][name] = {k: {
                    'minimum': arm[k]['minimum'],
                    'required': {z: arm[k]['directions'][z] for z in arm[k]['required']},
                } for k in EDGES}
    return markets, cases


def load(lab, edition):
    require(edition in ('A', 'B'), 'Two authorized source editions')
    m, y, h = archive(lab, edition)
    p, p0 = original(lab, edition, m)
    quotes, q0 = single_row(lab)
    method = 'level' if edition == 'A' else 'spot'
    return {'original': examine(p, y, method), 'quote_only': examine(quotes, y, method),
            'proof': [h, p0, q0]}


def calculate(lab):
    lab = Path(lab).resolve()
    require(lab.is_dir() and not lab.is_relative_to(ROOT), 'Authorized private laboratory')
    code = signatures()
    a, b = (load(lab, ed) for ed in 'AB')
    require(a == b and code == signatures(), 'Exact two-edition address classification and immutable inputs')
    whole, cases = summarize(a)
    return {'id': 896, 'source': code, 'private': canonical(a), 'counts': [22, 1856, 2, 128],
            'all': whole, 'cases': cases, 'model_solves': 0}


def verify(body):
    fields = {'id', 'source', 'private', 'counts', 'all', 'cases', 'model_solves'}
    require(set(body) == fields and body['id'] == 896 and body['source'] == signatures()
            and len(bytes.fromhex(body['private'])) == 32 and body['counts'] == [22, 1856, 2, 128]
            and body['model_solves'] == 0 and tuple(body['all']) == tuple(body['cases']) == MARKS,
            'Frozen public #896 archive')
    for mark in MARKS:
        require(set(body['all'][mark]) == set(EDGES) and set(body['cases'][mark]) == set(TARGETS),
                'Complete separate marks')
        for group in body['all'][mark].values():
            require(set(group) == {'excluded', 'min_directions', 'price_only', 'required', 'anchor_veto'}
                    and len(group['min_directions']) == 6 and set(group['required']) == set(NAMES)
                    and set(group['anchor_veto']) == {'over', 'under', 'mixed'}
                    and all(type(n) is int and 0 <= n <= 22 for n in
                            [group['excluded'], group['price_only'], *group['min_directions'],
                             *group['required'].values(), *group['anchor_veto'].values()])
                    and sum(group['min_directions']) + group['excluded'] == 22
                    and sum(group['anchor_veto'].values()) == group['excluded']
                    and all(n <= 22 - group['excluded'] for n in group['required'].values())
                    and group['price_only'] <= 22 - group['excluded'], 'Complete monthly partitions')
        require(body['all'][mark]['observed_prior']['excluded'] == 0, 'Feasible observed-anchor relaxation')
        for case in body['cases'][mark].values():
            require(set(case) == {'quote_only', 'historical'}, 'Keep the old comparator separate')
            for arm in case.values():
                require(set(arm) == set(EDGES), 'Both anchor definitions')
                for row in arm.values():
                    require(set(row) == {'minimum', 'required'} and type(row['minimum']) is int
                            and 0 <= len(row['required']) <= row['minimum'] <= len(NAMES)
                            and set(row['required']).issubset(NAMES)
                            and set(row['required'].values()).issubset(SIDES),
                            'Categorical case diagnostics only')
    return body['counts']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish, 'Independent private inputs needed for an aggregate receipt')
    result = calculate(args.lab) if args.lab else read(PUBLIC)
    counts = verify(result)
    if args.publish:
        seal(PUBLIC, result)
    elif args.lab and PUBLIC.exists():
        require(result == read(PUBLIC), 'Private aggregate exactly reproduces signed public archive')
    print('Validated #896', counts)


if __name__ == '__main__':
    main()
