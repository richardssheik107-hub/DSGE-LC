"""Reproducible plant-availability timing study. No private records or policy needed."""
import argparse
import csv
from contextlib import ExitStack
from itertools import product
from pathlib import Path

import numpy as np

from . import outage_audit as oa, outage_calendar as oc
from .record import (VERIFY, check_hashes, close, digest, fingerprints, private_directory, read,
                     require, write_json)

on = oa.on
FILES = list(dict.fromkeys([*oa.FILES, *oc.FILES, Path(__file__).resolve()]))
OUT = VERIFY / "lc_evidence_outage_news_20261223.json"
SCENARIOS = list(product(on.ROUTES, [0, 1, 2, 3], [1, 2, 3, 6]))
FOCUS = '214_buffer'
WINDOW = 68
LONG = 136
STEP = .01
SMALL = .001
FIELDS = ['spot', 'forward', 'basis', 'q', 'planned', 'c', 'inv', 'physical', 'earmarked', 'client',
          'q_sc', 'q_mica', 'q_salt', 'a_sc', 'a_mica', 'a_salt', 'ds', 'batch_new', 'j', 'capacity']
POS = [on.NAMES.index(key) for key in FIELDS]
SECTIONS = ['notice', 'start', 'last', 'restored']
TABLES = ['linear', 'states', 'impulse', 'matrices', 'deterministic', 'checks', 'calendar']
PLAN = dict(cases=on.pd.NAMES, focus=FOCUS, routes=on.ROUTES, leads=[0, 1, 2, 3], durations=[1, 2, 3, 6],
            horizon=WINDOW, terminal_check=LONG, step=STEP, small=SMALL, fields=FIELDS,
            sections=SECTIONS, coordinates=oc.COORDS,
            programming='One-sided margins 1e-8, independent primal and dual witnesses within 1e-9',
            definition='Date zero is information arrival. Derivatives in logs with respect to -log availability. '
                       'Basis uses log(F/P). Unchanged innovation distribution at the stochastic tangent. '
                       'Finite steps use deterministic equations with a first-order terminal closure.',
            observation='Calendar contrasts relative to June. Signed declines in daily rates and monthly '
                        'quantities. Independent printed rounding bounds enlarge the admissible box.',
            controls='Synthetic sensitivity only. Not calibrated outages, predictive accuracy or inference.')


def streams(stack, root):
    sinks = {name: stack.enter_context((root / (name+'.csv')).open('x', newline='', encoding='utf-8-sig'))
             for name in TABLES}
    outputs = {}

    def put(name, **row):
        if name not in outputs:
            outputs[name] = csv.DictWriter(sinks[name], fieldnames=tuple(row), lineterminator='\n')
            outputs[name].writeheader()
        require(len(row) == len(outputs[name].fieldnames), 'Missing column')
        outputs[name].writerow(row)
    return put


def matrices(put, s):
    meta = dict(anchor_state=s.center, scales=s.m.scale, prices=s.m.positive_anchor, holdings=s.hedge,
                log_observation=s.origin, route_weights=s.m.shares, input_assumption=s.m.expo,
                slopes=s.m.slopes, kernel=s.m.eps, probabilities=s.m.prob,
                innovation_scales=s.m.p.shock_scales)
    for name, arr in dict(**meta, G=s.G, T=s.T, **s.J).items():
        for (row, col), value in np.ndenumerate(np.atleast_2d(arr)):
            put('matrices', case=s.name, matrix=name, i=row, j=col, value=value)
    responses = s.innovations(WINDOW)
    for h, row in enumerate(responses):
        for key, values in zip(s.m.p.shock_names, row.T, strict=True):
            put('impulse', case=s.name, innovation=key, h=h, **dict(zip(on.NAMES, values, strict=True)))
    return dict(inactive=float(abs(responses[:, :, 3]).max()),
                future=float(abs(responses[:-1, 1] - responses[1:, 0]).max()))


def maximum(rows):
    return {k: (min if k == 'floor' else max)(r[k] for r in rows) for k in rows[0]}


def scenario(s, key, put):
    route, lead, duration = key
    head = dict(case=s.name, route=route, lead=lead, duration=duration)
    d = on.shock(*key, WINDOW)
    v, g = s.linear(d)
    linear = oa.tangent(s, v, g, d)
    for h, (vec, obs) in enumerate(zip(v, g, strict=True)):
        put('linear', **head, h=h, **dict(zip(on.NAMES, obs, strict=True)))
        put('states', **head, h=h, **{f'x{i}': x for i, x in enumerate(vec[:s.m.ns])},
            **{f'y{i}': y for i, y in enumerate(vec[s.m.ns:])})
    checks = []
    values = {}
    for step, path in [(STEP, d), (-STEP, d), (SMALL, d), (-SMALL, d),
                       (STEP, on.shock(*key, LONG))]:
        inc, ledger = oa.deterministic(s, path*step)
        checks.append(ledger)
        if len(path) == WINDOW+1:
            values[step] = inc
            if abs(step) == STEP:
                for h, row in enumerate(inc):
                    put('deterministic', **head, h=h, d=step,
                        **dict(zip(on.NAMES, row, strict=True)))
        else:
            longer = inc
    slope = {a: oa.peak((values[a]-values[-a])/(2*a)-g) for a in (STEP, SMALL)}
    audit = dict(**linear, **maximum(checks), difference_01=slope[STEP], difference_001=slope[SMALL],
                 ratio=slope[SMALL]/max(slope[STEP], 1.e-12),
                 response_error=oa.peak(values[STEP]-STEP*g),
                 terminal_36=oa.peak(longer[:36]-values[STEP][:36]),
                 terminal_69=oa.peak(longer[:WINDOW+1]-values[STEP]))
    put('checks', **head, **audit)
    return g, values[STEP], audit


def release_account(s, x):
    """Free stock production, net flexible offtake and order coverage at notice."""
    b = s.anchor
    frac = lambda key: b[key][0]/b['q'][0]
    def delta(key):
        return float(frac(key)*x[on.NAMES.index(key)])
    terms = dict(added=delta('inv'), production=delta('q'), flexible=-delta('ds'),
                 batches=-delta('batch_new'))
    close(terms['added'], terms['production']+terms['flexible']+terms['batches'], 1.e-10)
    return terms


def capture(response):
    return {f'{r}/{l}/{u}': g[[0, l, l+u-1, l+u]][:, POS].tolist()
            for (r, l, u), g in response.items()}


def replacement(route, row):
    """Other technologies' output change over lost route volume. Signed."""
    delta = np.array([row[FIELDS.index('q_'+k)] for k in on.ROUTES]) * on.pd.mr.rd.SHARES
    loss = -delta[on.ROUTES.index(route)]
    require(abs(loss)>1.e-12, 'Unmeasurable lost quantity')
    close(delta.sum(), row[FIELDS.index('q')], 1.e-10)
    return float((delta.sum()+loss)/loss)


def span(vals):
    return [float(min(vals)), float(max(vals))]


def section(rows):
    p, f, basis, q, plan, c, inv, stock = rows[:, :8].T
    return dict(n=len(rows), positive_price=int(np.sum(p>0)), negative_output=int(np.sum(q<0)),
                positive_basis=int(np.sum(basis>0)), positive_free=int(np.sum(inv>0)),
                positive_inventory=int(np.sum(stock>0)), lower_plan=int(np.sum(plan<0)),
                lower_order=int(np.sum(c<0)), free_vs_total=int(np.sum(inv*stock<0)),
                price_span=span(p), output_span=span(q), free_span=span(inv), stock_span=span(stock))


def reduce_grid(grid):
    groups = {}
    for label, include in [('unexpected', [0]), ('announced', [1, 2, 3])]:
        records = [(key.split('/')[0], rows) for key, rows in grid.items()
                   if int(key.split('/')[1]) in include]
        matrix = np.array([rows for _, rows in records])
        groups[label] = {name: section(matrix[:, j]) for j, name in enumerate(SECTIONS)}
        groups[label]['substitution'] = span([replacement(k, rows[1]) for k, rows in records])
    return groups


def run_case(name, put, bounds):
    s = on.News(name)
    quality = dict(**s.check, **matrices(put, s))
    full, finite, checks = {}, {}, []
    for key in SCENARIOS:
        g, v, check = scenario(s, key, put)
        full[key], finite[key] = g, v
        checks.append(check)
    calendar = oc.evaluate(full, PLAN['durations'], bounds)
    for row in calendar['table']:
        put('calendar', case=name, **row)
    for r, w in zip(calendar['table'], oc.timing_rows(finite, on.ROUTES, PLAN['durations'])[0], strict=True):
        r['finite'] = w.tolist()
    view = capture(full)
    study = dict(quality=quality, errors=maximum(checks), calendar=calendar,
                 counts=reduce_grid(view), representative={})
    for key in [('mica', 0, 2), ('mica', 1, 2), ('mica', 1, 6)]:
        route, l, u = key
        study['representative'][f'{route}/{l}/{u}'] = dict(grid=view[f'{route}/{l}/{u}'],
            release=release_account(s, full[key][0]), finite=finite[key][:l+u+1, POS].tolist())
    return study, np.array(list(view.values())), full


def combined(cases, grids):
    table = np.array(grids)
    rows = table.reshape(-1, len(SECTIONS), len(FIELDS))
    agg = [FIELDS.index(k) for k in ('spot', 'forward', 'q', 'c', 'inv', 'physical', 'j', 'capacity')]
    answer = dict(overall={k: section(rows[:, i]) for i, k in enumerate(SECTIONS)},
                  aggregate_span=float(np.ptp(table[:, :, :, agg], axis=0).max()),
                  route_span=float(np.ptp(table[:, :, :, 10:13], axis=0).max()))
    for label, n in [('unexpected', 12), ('announced', 36)]:
        sel = [j for j, (_, lead, _) in enumerate(SCENARIOS) if bool(lead) == (label=='announced')]
        require(len(sel)==n, 'Timing grouping')
        section_rows = table[:, sel].reshape(-1, len(SECTIONS), len(FIELDS))
        answer[label] = {k: section(section_rows[:, i]) for i, k in enumerate(SECTIONS)}
        answer[label]['substitution'] = span([x for rec in cases.values()
                                            for x in rec['counts'][label]['substitution']])
    return answer


def run(out):
    root = private_directory(out)
    bounds = oc.targets()
    data = dict(plan=PLAN, sha256_lf=fingerprints(FILES), cases={})
    write_json(root/'design.json', dict(plan=PLAN, sha256_lf=data['sha256_lf']))
    grids, aggregate, technology = [], 0., 0.
    with ExitStack() as stack:
        put = streams(stack, root)
        for name in on.pd.NAMES:
            print(name, flush=True)
            study, grid, curves = run_case(name, put, bounds)
            data['cases'][name] = study
            grids.append(grid)
            if name == on.pd.NAMES[0]:
                control = curves
            else:
                for key in curves:
                    diff = curves[key]-control[key]
                    aggregate = max(aggregate, oa.peak(diff[:, :13], diff[:, 19:]))
                    technology = max(technology, oa.peak(diff[:, 13:16]))
    data['summary'] = combined(data['cases'], grids)
    data['summary'].update(aggregate_vs_control=aggregate, routes_vs_control=technology)
    data['local_sha256'] = {k: digest(root/k) for k in ['design.json']+[t+'.csv' for t in TABLES]}
    write_json(root/'audit.json', data)
    return data

def validate(v):
    check_hashes(v, FILES)
    require(v['plan'] == PLAN and list(v['cases']) == on.pd.NAMES, 'Registered cases')
    expected = ['design.json'] + [name+'.csv' for name in TABLES]
    require(list(v['local_sha256']) == expected and all(len(z) == 64 for z in v['local_sha256'].values()),
            'Output fingerprints')
    targets = oc.targets()
    codes = [f'{r}/{s}/{n}/{d}' for r in on.ROUTES for s, n in oc.TIMINGS for d in PLAN['durations']]
    for case in v['cases'].values():
        q, e = case['quality'], case['errors']
        require(q['neutral']==3 and q['radius']<1.00002 and q['slack']>0 and q['condition']<1.e6
                and q['hedge']<1.e-7 and max(q[k] for k in ['inactive', 'future', 'steady', 'linear'])<1.e-8,
                'Baseline equilibrium')
        require(e['hours'] < 1 and e['intensity'] < 1 and e['floor'] > 0 and e['iterations'] <= 30,
                'Regime or determinism')
        require(max(e[k] for k in ['stacked', 'linear_path', 'log_links', 'plant', 'physical',
                    'cash', 'resources', 'plant_conditions', 'normalized', 'raw']) < 1.e-8, 'Equation checks')
        require(e['ratio']<.1 and e['difference_001']<5.e-5 and np.isfinite(list(e.values())).all(),
                'Derivative convergence')
        cal = case['calendar']
        require([r['timing'] for r in cal['table']] == codes and
                np.isfinite([r['finite'] for r in cal['table']]).all() and len(cal['tests'])==6, 'Calendar')
        for key, X, box in oc.inputs(cal['table'], targets):
            record = cal['tests'][key]
            require(record['rows']==len(X), 'Direction support')
            oc.certificate(X, record['signs'])
            oc.certificate(X, record['proportional'], box)
        for tag, n in [('announced', 36), ('unexpected', 12)]:
            for index in SECTIONS:
                require(case['counts'][tag][index]['n'] == n, 'Incomplete')
        profiles = case['representative']
        require(list(profiles)==['mica/0/2', 'mica/1/2', 'mica/1/6'], 'Comparison')
        for key, value in profiles.items():
            a = value['release']
            close(a['added'], a['production']+a['flexible']+a['batches'])
            g = np.array(value['grid'])
            require(g.shape == (4, len(FIELDS)) and oa.peak(g[:, 0]+g[:, 2]-g[:, 1])<1.e-10, 'Basis')
            _, lead, duration = key.split('/')
            h = int(lead) + int(duration)
            f = np.array(value['finite'])
            require(f.shape == (h+1, len(FIELDS)) and
                    oa.peak(f[[0, int(lead), h-1, h]]-STEP*g)<=e['response_error']+1.e-12,
                    'Finite perturbation')
    for tag, n in [('announced', 36), ('unexpected', 12), ('overall', 48)]:
        for index in SECTIONS:
            z = v['summary'][tag][index]
            require(z['n'] == n*len(on.pd.NAMES), 'Summary counts')
            if tag!='overall':
                items = [case['counts'][tag][index] for case in v['cases'].values()]
            else:
                items = [v['summary'][k][index] for k in ['announced', 'unexpected']]
            for key, value in z.items():
                require(value == (span([u for a in items for u in a[key]]) if key.endswith('_span')
                                  else sum(a[key] for a in items)), 'Summary field '+key)
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path)
    p.add_argument('--publish', action='store_true')
    arg = p.parse_args()
    if arg.out is None:
        require(not arg.publish, 'Need a new output directory')
        validate(read(OUT))
        print('Public direction certificates and checks only. Paths not recomputed.')
        return
    data = validate(run(arg.out))
    if arg.publish:
        write_json(OUT, data)
    if OUT.exists():
        require(data == validate(read(OUT)), 'Local result differs from the saved audit')
    print('Completed', len(SCENARIOS)*len(data['cases']), 'cases')


if __name__ == '__main__':
    main()
