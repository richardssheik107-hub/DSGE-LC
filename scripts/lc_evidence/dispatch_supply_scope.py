"""#808. Fixed domestic sellers, battery use bounds and same-month gross imports."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from . import dispatch_external_supply as supply
from .record import ROOT, VERIFY, fingerprints, months, read, require


REG = ROOT/'references/lc_evidence_dispatch_supply_scope_20261229.json'
PUBLIC = VERIFY/REG.name
D_REG = ROOT/'references/lc_evidence_dispatch_20261227.json'
FILES = [*supply.FILES, supply.PUBLIC, REG, D_REG, Path(__file__).resolve(),
         ROOT/'scripts/lc_evidence/dispatch_accounts.py',
         ROOT/'tests/test_lc_dispatch_supply_scope.py']
A, E, LATE, R = F(99, 100), F(1, 4), F(1, 4), F(3, 32)
THETA = F(9, 10)
STATUS = ('inside', 'short', 'excess', 'unresolved')


def seal(results):
    payload = json.dumps([fingerprints(FILES), results], sort_keys=True, separators=(',', ':'))
    return sha256(payload.encode()).hexdigest()


def bounds(values, h):
    """One transition. Margins: m >= 0, M-m >= 0, unassigned gate net of I+X."""
    q, old, new, b, m, i, x = values
    require(h >= 0 and min(values) > h, 'Strictly positive printed levels')
    g = q+A*old-new
    gl, gu = g-(2+A)*h, g+(2+A)*h
    require(gl > 0, 'Positive gate throughout the box')
    return {'gate': (gl, gu),
            'ratio': (gl/(b+h), gu/(b-h)),
            'need': (b-h-gu, b+h-gl),
            'slack': (m-b+gl-2*h, m-b+gu+2*h),
            'other': ((1-THETA)*gl-i-x-2*h, (1-THETA)*gu-i-x+2*h)}


def status(item):
    if item['need'][0] >= 0 and item['slack'][0] >= 0:
        return 'inside'
    if item['slack'][1] < 0:
        return 'short'
    if item['need'][1] < 0:
        return 'excess'
    return 'unresolved'


def order_limit(values, h):
    q, old, new = values[:3]
    gate = bounds(values, h)['gate'][0]
    return THETA*min(gate/(1-(1-A)*R), (min(old, new)-h)/(E/A+R),
                     (q-h)/(1-E+E/A))


def corners(values, h, c):
    """Rebuild first and second receipts and the entire gate from the free stock."""
    require(c > 0, 'Positive constant order')
    hold = R*c
    early = E*((1-LATE)*c+LATE*c)/A
    picked = (1-LATE)*c-hold + LATE*c+A*hold
    batch = (1-E)*c+early
    require(0 < hold <= E*(1-LATE)*c and c == picked+(1-A)*hold,
            'Pickup protected by the first lot and constant backlog')
    rows = []
    for d in product((-h, h) if h else (0,), repeat=7):
        q, old, new, b, m, i, x = (v+dv for v, dv in zip(values, d, strict=True))
        prev = THETA*old-early-hold
        end = THETA*new-early-hold
        unassigned = THETA*q-batch
        flex = A*prev+unassigned-end
        require(min(prev, end, unassigned, picked, flex) > 0, 'Interior physical lots')
        gate = (picked+flex)/THETA
        need = b-gate
        rows.append(dict(gate=gate, ratio=gate/b, need=need, slack=m-need,
                         other=gate-picked-flex-i-x))
    return {k: (min(v[k] for v in rows), max(v[k] for v in rows)) for k in rows[0]}


def summarize(panel, days, h):
    require(days == months(days[0], days[-1]) and len(days) >= 2 and set(days) <= panel.keys(),
            'Opening and all monthly history in one edition')
    entries = {}
    for prev, day in zip(days[:-1], days[1:], strict=True):
        v = panel[day]
        entries[day] = tuple(F(x) for x in (v['Q'], panel[prev]['R'], v['R'],
                                           v['B'], v['M'], v['I'], v['X']))
    # Select one positive order before varying endpoint roundings. The order
    # is free, including the two inherited cohorts. No fitting to an old root.
    c = min(order_limit(row, h) for row in entries.values())/2
    ratios, cases = [], {k: [] for k in STATUS}
    for day, row in entries.items():
        item = bounds(row, h)
        require(item == corners(row, h, c), 'Analytical and direct physical extrema agree')
        require(item['ratio'][1] < 1 and item['other'][0] > 0,
                'Battery capacity and residual domestic outlets')
        ratios.append(item['ratio'])
        cases[status(item)].append(day)
    lo, hi = zip(*ratios, strict=True)
    return dict(n=len(entries), gate_ppm=[supply.ppm(min(lo)), supply.ppm(max(hi), True)],
                intersection_ppm=[supply.ppm(max(lo)), supply.ppm(min(hi), True)],
                lots=True, outlets=True, counts={k: len(v) for k, v in cases.items()},
                exceptions={k: cases[k] for k in STATUS[1:]})


def design():
    plan = read(REG)
    supply.verify(read(supply.PUBLIC))
    require(plan['id'] == 808 and plan['window'] == read(supply.REG)['windows']['main']
            and plan['opening'] == '2025-04' and plan['radius_tonnes'] == [0, .5, 2]
            and plan['editions'] == read(supply.REG)['sources'][1:]
            and F(*plan['survival']) == A and F(*plan['seller_share']) == THETA
            and read(D_REG)['arms']['both'] == [.5, 1, 0] and R == E*(1-LATE)/2,
            'Unchanged D lots and #806 main comparison')
    days = [plan['opening']]+months(*plan['window'])
    require(days == months('2025-04', '2025-12'), 'April as opening only')
    return plan, days


def compute(study):
    plan, days = design()
    require(supply.compute(study)[0] == read(supply.PUBLIC), 'Reproduce the #806 signed results')
    src = supply.source
    sheets = src.records(study, read(src.REG))
    tables = dict(zip(read(supply.REG)['sources'], sheets, strict=True))
    results = {cover: {str(h): summarize(tables[cover], days, F(h))
                       for h in plan['radius_tonnes']} for cover in plan['editions']}
    return dict(id=808, results=results, source=seal(results))


def verify(data):
    plan, days = design()
    require(set(data) == {'id', 'source', 'results'} and data['id'] == 808
            and set(data['results']) == set(plan['editions']) and data['source'] == seal(data['results']),
            'Signed public scope results')
    for tab in data['results'].values():
        require(set(tab) == {'0', '0.5', '2'}, 'Centre and two precision envelopes')
        last = None
        for radius in plan['radius_tonnes']:
            row = tab[str(radius)]
            require(set(row) == {'n', 'gate_ppm', 'intersection_ppm', 'lots', 'outlets',
                                 'counts', 'exceptions'} and row['n'] == len(days)-1
                    and row['lots'] is True and row['outlets'] is True, 'Scope and complete lots')
            a, b = row['gate_ppm']
            l, u = row['intersection_ppm']
            require(0 < a <= u < l <= b < supply.PPM, 'Strictly smaller gate, no fixed use share')
            if last:
                require(a <= last[0] and b >= last[1] and l <= last[2] and u >= last[3],
                        'Wider rounding cannot tighten this outer box')
            last = a, b, l, u
            n, errors = row['counts'], row['exceptions']
            dates = sum(errors.values(), [])
            require(set(n) == set(STATUS) and set(errors) == set(STATUS[1:])
                    and sum(n.values()) == row['n'] and 0 < n['inside'] < row['n']
                    and all(n[k] == len(errors[k]) for k in errors)
                    and len(dates) == len(set(dates)) and set(dates) <= set(days[1:])
                    and n['excess'] == n['unresolved'] == 0 and errors == tab['0']['exceptions'],
                    'Every failed month retained under both rounding bands')
    return data['source']


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--study', type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    require(args.study or not args.publish, 'No publication without original sources')
    if args.study:
        result = compute(args.study.resolve())
        verify(result)
        if args.publish:
            supply.save_new(PUBLIC, result)
        require(result == read(PUBLIC), 'Local replay and public receipt must agree')
    print('Full replay' if args.study else 'Portable only', verify(read(PUBLIC)))


if __name__ == '__main__':
    main()
