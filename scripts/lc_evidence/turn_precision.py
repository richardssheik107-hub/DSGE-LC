"""Independent fixed-rule precision check on the two re-solved C switch histories."""
import argparse
from pathlib import Path
import numpy as np

from . import turn_precision_decimal as high, turn_precision_grid as grid, turn_precision_path as sim
from . import euler_precision as ep
from .record import VERIFY, check_hashes, fingerprints, finish, private_directory, read, require, write_json

PLAN, sm = sim.PLAN, sim.sm
OUT = VERIFY/'lc_evidence_turn_precision_20261220.json'
FILES = list(dict.fromkeys([*sim.FILES, *(Path(m.__file__).resolve() for m in (ep, high, grid)),
                            Path(__file__).resolve()]))


def split(bb, cb, bc, cc):
    """Arguments are rule, then state source. Average both exact orderings."""
    policy = ((cb-bb)+(cc-bc))/2
    history = ((bc-bb)+(cc-cb))/2
    require(abs(policy+history-(cc-bb)) < 1e-14, 'Accounting reconciliation')
    return policy, history


def fixed(m, state, ids, tables, saved, log):
    """Evaluate one policy throughout the block, without modifying the outer path."""
    stats, eq, branches, terms, trace, z = sm.scalar(m, state)
    own = ids['path'] == ids['rule']
    gap = None
    if own:
        require(set(eq) == set(saved), 'Condition list')
        gap = max(abs(eq[k]-saved[k]) for k in eq)
        require(stats['passed'] == (max(map(abs, saved.values())) <= PLAN['raw']), 'Gate change')
        if log:
            gap = max(gap, sim.prior.stored_gap(log, trace, eq, stats, state))
        require(gap < PLAN['scalar_match'], 'Archive or batched path gap')
    c = trace[0][1]
    table = {'consumption': np.array([u.consumption for _, u, _ in trace[1:]])}
    owners = ep.diagnostics(c, table, m.p, eq, PLAN['digits'])
    net = state.bonds.copy()
    net[1:] += state.old_positions*(c.spot-state.old_forward)
    for j, v in enumerate(owners):
        tables['owners.csv'].append(dict(**ids, **v, previous=state.bonds[j], settled=net[j],
            next=c.next_bonds[j], relative=c.consumption[j]/m.c0.consumption[j],
            min_next=table['consumption'][:, j].min(), max_next=table['consumption'][:, j].max()))
    for name, rows in [('branches.csv', branches), ('envelopes.csv', terms)]:
        tables[name].extend(dict(**ids, **r) for r in rows)
    tables['conditions.csv'].append(dict(**ids, **eq))
    row = dict(**ids, **stats, bI=state.bonds[1], netI=net[1], nextI=c.next_bonds[1],
        match=gap, bond_price=1/c.gross_rate, mean_future=table['consumption'][:, 1].mean(),
        next_range=np.ptp(table['consumption'][:, 1]), non_I=max(abs(eq[k]) for k in eq if k != sm.I_EULER),
        excess=[k for k, value in eq.items() if abs(value) > PLAN['raw']])
    tables['scalar.csv'].append(row)
    return row, z, trace


def summaries(arm, h, cell):
    bb, cb, bc, cc = [cell[k] for k in ('BB', 'CB', 'BC', 'CC')]
    policy, history = split(bb['e35'], cb['e35'], bc['e35'], cc['e35'])
    return dict(arm=arm, h=h, **{k: v['e35'] for k, v in cell.items()},
        policy=policy, history=history, cI_ratio=cc['cI_rel'], bI=cc['bI'], netI=cc['netI'],
        cI_diff=cc['cI']-bb['cI'], bI_diff=cc['bI']-bb['bI'], netI_diff=cc['netI']-bb['netI'],
        slope=cc['abs_euler_slope'], next_min=cc['future_cI_min'], non_I=cc['non_I'],
        raw=cc['raw'], worst=cc['worst'], ok=cc['passed'])


def condition(models, paths, tables):
    points, failed, pairs = {}, {}, []
    for arm in sim.ARMS:
        for h in sim.DATES:
            cell = {}
            for path in models:
                state, saved, log = paths[path, arm][h]
                for rule, m in models.items():
                    ids = dict(path=path, rule=rule, arm=arm, h=h)
                    v, z, trace = fixed(m, state, ids, tables, saved, log)
                    cell[rule+path] = v
                    if rule == path == 'C':
                        points[arm, h] = z
                        require(v['passed'] == (log is None), 'Unreported rejection')
                        if log:
                            require(v['excess'] == [sm.I_EULER] and np.array_equal(
                                trace[0][0], m.pack_state(m.unpack_state(trace[0][0]))) and
                                state.as_dict() == log['state'], 'Fixed failure state')
                            failed[arm, h] = trace, v, log['errors'][sm.I_EULER]
            pairs.append(summaries(arm, h, cell))
    return points, failed, pairs


def precision(m, failed, tables):
    engine = high.Reprice(m)
    report = []
    for (arm, h), (trace, v, binary) in failed.items():
        x, future = engine.check(trace, PLAN['digits'])
        tables['decimal.csv'].append(dict(arm=arm, h=h, **x))
        tables['decimal_children.csv'].extend(dict(arm=arm, h=h, **y) for y in future)
        a = float(x['e35'])
        report.append(dict(arm=arm, h=h, archived=binary, scalar=v['e35'], arithmetic=v['decimal'],
            rebuilt=a, rounding_gap=abs(a-binary), gate_distance=a-PLAN['raw'],
            branches=len(future), **{k: x[k] for k in ('state_gap', 'control_gap', 'future_gap', 'settlement')}))
        print('C', arm, h, binary, a, flush=True)
    return report


def details(tables):
    s, b = tables['scalar.csv'], tables['branches.csv']
    own = [r for r in s if r['rule'] == r['path'] == 'C']
    c = [r for r in b if r['rule'] == r['path'] == 'C']
    return dict(points=len(s), children=len(b)-len(s), conditions=len(tables['conditions.csv'])*431,
        bridge=max(r['raw'] for r in tables['bridge.csv']), out_of_gate=sum(not r['passed'] for r in own),
        match=max(r['match'] for r in s if r['match'] is not None), settlement=max(r['settlement'] for r in s),
        summation=max(r['decimal_error'] for r in s), stock=min(r['stock_gap'] for r in own),
        other=max(r['non_I'] for r in own), margins={k: min(r[k] for r in c)
        for k in ['capacity', 'delivery', 'wealth', 'debt', 'collateral', 'min_c', 'denom_min', 'denom_prod', 'J']})


def validate(r):
    check_hashes(r, FILES)
    require(r['plan'] == PLAN and r['rule_then_state'] == ['BB', 'CB', 'BC', 'CC'], 'Design')
    d = r['detail']
    require(d['points'] == 48 and d['children'] == 768 and d['conditions'] == 48*431
            and 0 < d['other'] < PLAN['raw'] and 0 < d['bridge'] < PLAN['raw']
            and d['out_of_gate'] == 3 and min(*d['margins'].values(), d['stock']) > 0
            and 0 <= d['match'] < PLAN['scalar_match'] and 0 <= d['settlement'] <= PLAN['settlement']
            and 0 <= d['summation'] < PLAN['decimal_match'], 'Arithmetic, feasibility, coverage')
    paths = {(p['path'], p['arm']): p for p in r['paths']}
    order = [(a, h) for a in sim.ARMS for h in sim.DATES]
    failures = [(5, 68), (6, 67), (6, 68)]
    for arm in sim.ARMS:
        for name in ('B', 'C'):
            p = paths[name, arm]
            require(p['n'] == 66 and p['archived'] == (61 if name == 'B' else 66)
                    and p['first'] == min(p['rejected']) and p['before'] <= PLAN['raw'] < p['peak']
                    and p['match'] < PLAN['scalar_match'], 'Own history')
        require(paths['B', arm]['first'] < PLAN['cut'] and paths['C', arm]['rejected'] ==
                [h for a, h in failures if a == arm], 'Retain failed prefixes')
    require(len(r['paths']) == 4 and [(q['arm'], q['h']) for q in r['pairs']] == order and
            [(q['arm'], q['h']) for q in r['precision']] == failures, 'Date selection')
    for v in r['pairs']:
        policy, history = split(*(v[k] for k in r['rule_then_state']))
        bad = (v['arm'], v['h']) in failures
        require(policy == v['policy'] and history == v['history'] and v['ok'] == (not bad)
                and (v['raw'] > PLAN['raw']) == bad and v['raw'] == max(v['non_I'], abs(v['CC']))
                and (not bad or v['worst'] == sm.I_EULER), 'Sign or gate')
    for q in r['precision']:
        p = r['pairs'][order.index((q['arm'], q['h']))]
        require(q['branches'] == 16 and q['scalar'] == p['CC'] and q['archived'] > PLAN['raw']
                and abs(q['scalar']-q['arithmetic']) <= PLAN['decimal_match']
                and abs(q['archived']-q['scalar']) <= PLAN['scalar_match']
                and q['gate_distance'] == q['rebuilt']-PLAN['raw'] > 0
                and q['rounding_gap'] == abs(q['rebuilt']-q['archived'])
                and max(q[k] for k in ('rounding_gap', 'control_gap', 'state_gap', 'future_gap'))
                < PLAN['scalar_match'] and q['settlement'] <= PLAN['settlement'], 'Precision comparison')
    for (kind, a, h), v in zip(((k, *t) for k in ('fit', 'union') for t in order), r['support'], strict=True):
        require((v['grid'], v['arm'], v['h']) == (kind, a, h) and v['nodes'] ==
                (19000 if kind == 'fit' else 171000) and 0 <= v['children'] <= 16
                and (v['gap'] is None or PLAN['support_guard'] < v['gap'] <= v['distance']+1e-12), 'Support')
    return r


def run(base, root, lab, out):
    sig = fingerprints(FILES)
    out = private_directory(out)
    models, info, paths, meta = sim.register(base, root, lab)
    tables = {k+'.csv': [] for k in ('paths', 'bridge', 'conditions', 'scalar', 'owners', 'branches',
                                     'envelopes', 'decimal', 'decimal_children', 'support')}
    replay, totals = {}, []
    for arm in sim.ARMS:
        for name, m in models.items():
            visits, checks, bridge, item = sim.replay(m, arm, paths, meta)
            tables['paths.csv'].extend(visits)
            tables['bridge.csv'].extend(bridge)
            replay[name, arm] = checks
            totals.append(item)
            print('Event 1013', name, arm, item['rejected'], flush=True)
    points, failed, pairs = condition(models, replay, tables)
    detail = details(tables)
    print('Original equations', detail, flush=True)
    support, tables['support.csv'] = grid.geometry(grid.grid(base, root, lab, info), points)
    print('Distance to grid union', [round(x['distance'], 6) for x in support[12:]], flush=True)
    exact = precision(models['C'], failed, tables)
    require(sim.sources(root, lab) == paths, 'Input drift')
    report = validate(dict(plan=PLAN, sha256_lf=sig, rule_then_state=['BB', 'CB', 'BC', 'CC'],
                      paths=totals, detail=detail, pairs=pairs, support=support, precision=exact))
    return finish(out, report, tables)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('base', 'root', 'lab', 'out'):
        cli.add_argument('--'+arg, type=Path)
    cli.add_argument('--publish', action='store_true')
    options = vars(cli.parse_args())
    publish = options.pop('publish')
    if any(options.values()):
        require(all(options.values()), 'All private directories required')
        result = run(**options)
        if publish:
            write_json(OUT, result)
        elif OUT.exists():
            require(result == read(OUT), 'Stored report differs. Preserve both.')
    else:
        require(not publish, 'Need full calculation to publish')
        result = validate(read(OUT))
    print('Checked', len(result['precision']), 'C failures on 2 histories')
