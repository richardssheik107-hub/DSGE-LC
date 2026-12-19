"""Re-read the D experiment, independently check its coverage, gates, losses and timing."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from . import turn_replay as run, stress_verify as verify, stress_tail_report as old_tail
from .record import VERIFY, check_hashes, digest, fingerprints, finish, private_directory, read, require, write_json

PLAN, audit, rp = run.PLAN, verify.audit, verify.rp
OUT = VERIFY/'lc_evidence_turn_replay_20261220.json'
FILES = list(dict.fromkeys([*run.FILES, *old_tail.FILES, *verify.FILES, Path(__file__).resolve()]))
RAW, SETTLE = PLAN['raw'], PLAN['settlement']
ARMS = range(7)


def check_errors(values, worst, peak):
    require(len(values) == 431 and np.isfinite(list(values.values())).all()
            and max(map(abs, values.values())) == abs(values[worst]) == peak, 'Original failure equations')


def checked_node(v):
    require('peak' in v and set(v['margin']) == set(run.MARGINS), 'Undefined node retained, cannot certify')
    margin = v['margin']
    physical = abs(v['E24']) <= RAW if v['active'] else v['E24'] > 0
    passed = (v['peak'] <= RAW and v['settlement'] <= SETTLE and min(margin.values()) > 0
              and physical and abs(v['parity']-v['E24']) <= RAW)
    require(v['passed'] == passed == (not v['reasons']), 'Raw, physical and carry gates')
    if not passed:
        check_errors(v['residuals'], v['worst'], v['peak'])
        require('state' in v and 'choice' in v, 'Retain rejected state and decision')
    return passed


def bridges(folder, index, config):
    summary = verify.boundaries(folder, index, config)
    for a, arm in enumerate(summary):
        archive = read(folder/f'tree{a}.json')
        for h, layer in enumerate(archive['nodes']):
            require(set(layer) == {'_'.join(map(str, p)) or 'root' for p in product(range(16), repeat=h)},
                    'Missing or repeated innovation history')
            for v in layer.values():
                checked_node(v)
                if h < 2:
                    require((v['choice']['inventory'] > 0) == v['active'] and v['choice']['inventory'] >= 0,
                            'End stock and active set')
                else:
                    require(not v['active'], 'Handoff outside inventory domain')
            item = arm['layers'][h]
            item.update(active=sum(v['active'] for v in layer.values()),
                min_slack=min(min(v['margin'].values()) for v in layer.values()),
                carry=max(abs(v['parity']-v['E24']) for v in layer.values()),
                min_inactive=min((v['E24'] for v in layer.values() if not v['active']), default=None),
                max_active=max((abs(v['E24']) for v in layer.values() if v['active']), default=None))
        probe = archive['probe']
        require(probe and abs(probe['max_raw']-arm['layers'][3]['peak']) < PLAN['scalar_match'],
                'Bridge probe')
        arm.update(scalar=probe['passed'], solution=archive['rule']['solution'], scaled=archive['rule']['scaled'])
    return summary


def check_loss(loss, tape, prefix, j, data, worst):
    seq, t = divmod(int(j), 66)
    require(loss['index'] == seq and loss['h'] == t and loss['branch'] == -1 and loss['prefix'] == prefix
            and loss['sequence'] == tape[seq, :t+1].tolist() and loss['settlement'] == data['settlement'][j]
            and loss['worst'] == worst[j] and not loss['domain'], 'Full rejected history')
    check_errors(loss['errors'], loss['worst'], data['raw_max'][j])
    s, c = loss['state'], loss['decision']
    state = [*s['z'], s['q_prev'], s['commitment_prev'], s['mature'], *s['construction'], *s['ramp'],
             *s['bonds'][:3], *s['old_positions'][:2], s['old_forward']]
    require(s['inventory_prev'] == c['inventory'] == 0 and
            state == [data[k][j] for k in audit.STATES] and
            all(loss['errors'][k] == data[k][j] for k in rp.E35) and
            all(c[key] == data[k][j] for k, key in run.path.KEYS.items()), 'Rejected state or control')
    if t < 65:
        require(c['next_bonds'][:3] == [data[k][j+1] for k in audit.STATES[11:14]], 'Rejected continuation')


def block(folder, index, config, task, m):
    mode, arm, k, pair, seed, tape = task
    name = f'{mode}{arm:02d}_0'
    tag = f'{name}_{k:04d}'
    p = folder/tag
    meta = read(p/'audit.json')
    spec = dict(tag=tag, kind=name, group=k, seed=seed, weights=config['weights'], code=digest(run.__file__))
    require(meta == index['parts'][tag] and meta['spec'] == spec and meta['history'] == digest(p/'history.npz')
            and meta['bad'] == digest(p/'failures.json') and meta['planned'] == tape.size
            and meta['paths'] == len(tape), 'Block integrity')
    with np.load(p/'history.npz', allow_pickle=False) as f:
        a, worst = f['data'], f['worst']
        require(np.array_equal(tape, f['seq']) and tuple(f['fields']) == rp.FIELDS and not f['archive'].size
                and len(worst) == len(a) == tape.size, 'Incomplete history, inspect retained failures')
    data = audit.table(a)
    stat = rp.describe(a)
    prefix = config['cases'][f'{arm}_{pair}']
    require(stat == meta['stats'] and not stat['domain'] and prefix['arm'] == arm
            and prefix['pair'] == list(divmod(pair, 16)), 'Joint state and raw gates')
    for j, bad in zip(np.flatnonzero(data['accepted'] == 0), read(p/'failures.json'), strict=True):
        check_loss(bad, tape, prefix, j, data, worst)
    lag = audit.timeline(m, a, tape, prefix['state'])
    acct, parity = audit.checks(m, a)
    rows = []
    for i, seq in enumerate(tape):
        sl = slice(i*66, (i+1)*66)
        bad = np.flatnonzero(data['accepted'][sl] == 0)
        peak = int(data['raw_max'][sl].argmax())
        rows.append(dict(mode=mode, arm=arm, tag=tag, event=k, index=i, pair=pair, draw=int(seq[peak]),
            paths=1, n=66, failed=len(bad), rejected=int(bool(len(bad))),
            first=int(3+bad[0]) if len(bad) else None, last=int(3+bad[-1]) if len(bad) else None,
            h=peak+3, at=i*66+peak, peak=float(data['raw_max'][sl][peak]), worst=str(worst[i*66+peak]),
            settlement=float(data['settlement'][sl].max()), inventory=float(np.max(abs(data['I'][sl]))),
            variance=float(data['variance'][sl].min()), lag=lag, accounting=acct, parity=parity,
            checks=int(np.isfinite(data['independent'][sl]).sum()),
            **{key: float(data[key][sl].min()) for key in rp.MARGINS}))
    require(all(sum(r[key] for r in rows) == stat[key] for key in ('n', 'failed', 'rejected', 'checks')),
            'Per-history counts')
    return rows


def aggregate(items):
    peak = max(items, key=lambda r: r['peak'])
    return dict(**{k: sum(r[k] for r in items) for k in ('n', 'paths', 'failed', 'rejected', 'checks')},
        **{k: peak[k] for k in ('tag', 'h', 'at', 'worst', 'peak')},
        first=min((r['first'] for r in items if r['first'] is not None), default=None),
        **{k: max(r[k] for r in items) for k in ('settlement', 'lag', 'accounting', 'parity', 'inventory')},
        **{k: min(r[k] for r in items) for k in (*rp.MARGINS, 'variance')})


def panels(m, folder, index, config):
    traces = []
    for item in run.tasks():
        traces.extend(block(folder, index, config, item, m))
    require(len(index['parts']) == 917 and {r['tag'] for r in traces} == set(index['parts']), 'D panels')
    groups = []
    for mode, arm in product(run.EXPECTED, ARMS):
        group = aggregate([r for r in traces if (r['mode'], r['arm']) == (mode, arm)])
        with np.load(folder/group['tag']/'history.npz', allow_pickle=False) as f:
            probe = audit.scalar(m, f['data'], group['at'], group['tag'], 'D')
        group.update(mode=mode, arm=arm, probe=probe)
        groups.append(group)
    prior = {(r['arm'], r['event']): r for r in config['prior']}
    events = []
    for r in traces:
        if r['mode'] == 'known':
            old = prior[r['arm'], r['event']]
            events.append(dict(arm=r['arm'], event=r['event'], peak_C=old['peak'], failed_C=old['failures'],
                 first_C=old['first'], peak_D=r['peak'], failed_D=r['failed'], first_D=r['first'], h=r['h']))
    return groups, events, traces


def flags(values):
    require(values.ndim == 2 and values.shape[1] == len(run.FIELDS) and np.isfinite(values).all(),
            'Tail coverage')
    d = dict(zip(run.FIELDS, values.T, strict=True))
    accepted = (d['peak'] <= RAW) & (d['settlement'] <= SETTLE) & (d['carry_error'] <= RAW)
    for k in (*run.MARGINS, 'E24'):
        accepted &= d[k] > 0
    require(np.array_equal(accepted, d['passed']) and d['collateral'].min() > 0 and
            d['variance'].min() > 0 and d['settlement'].min() >= 0 and d['peak'].min() >= 0, 'Tail gate')
    return d


def hits(rows, prefix):
    """Reconstruct the exact 4096 earliest-hit dates from sorted base-eight prefixes."""
    info = flags(rows)
    begin = flags(prefix)
    require(np.array_equal(begin['h'], np.arange(3, 65)) and np.all(begin['code'] == -1)
            and len(rows) == 4680, 'Tail prefix')
    before = int(min(begin['h'][begin['passed'] == 0], default=99))
    first = np.full(4096, before, dtype=int)
    levels = []
    for h in range(65, 69):
        part = rows[info['h'] == h]
        part = part[part[:, 0].argsort()]
        n = 8**(h-64)
        require(np.array_equal(part[:, 0], np.arange(n)), 'Economic branches')
        failed = part[:, 2] == 0
        first[(first == 99) & np.repeat(failed, 4096//n)] = h
        levels.append(dict(h=h, n=n, failed=int(failed.sum()), first=int((first == h).sum()),
                           peak=float(part[:, 3].max())))
    # Independent C counter also applies when only the raw or settlement tests can fail.
    if (before == 99 and all(info[k].min() > 0 for k in (*run.MARGINS, 'E24'))
            and info['carry_error'].max() <= RAW):
        old, _, layers = old_tail.first_hit(rows[:, :9])
        require(np.array_equal(old, first) and levels == layers, 'Independent first hits')
    return first, levels, before


def tail_match(folder, arm, table, first):
    with np.load(folder/f'known{arm:02d}_0_1013/history.npz', allow_pickle=False) as dat:
        hist, tape = audit.table(dat['data']), dat['seq'][0]
    require(tape.tolist() == [5]*61+[10, 13, 5, 14, 1], 'Realized full collateral history')
    code, initial, gap = 0, 99, 0.
    for j, sign in enumerate(tape):
        h = j+3
        if h >= 65:
            code = 8*code+int(sign)//2
        row = table[h, code if h >= 65 else -1]
        for k, name in [('peak', 'raw_max'), ('E24', 'inventory_gap'), ('settlement', 'settlement'),
                        ('variance', 'variance'), *((v, v) for v in run.MARGINS if v != 'collateral')]:
            gap = max(gap, abs(row[k]-hist[name][j]))
        require(row['collateral'] <= hist['collateral'][j]+PLAN['identity'], 'Worst collateral order')
        require(row['passed'] == (hist['accepted'][j] == 1 and row['carry_error'] <= RAW), 'Matched gate')
        if not row['passed']:
            initial = min(h, initial)
    require(first[code] == initial and gap < PLAN['scalar_match'], 'Realized event matches tail')
    first_failed = np.flatnonzero(hist['accepted'] == 0)
    return (float(gap), None if initial == 99 else initial,
            int(first_failed[0])+3 if len(first_failed) else None)


def tail_tree(folder, index, a):
    item = index['tails'][str(a)]
    f, bad = folder/f'arm{a}.npz', folder/f'loss{a}.json'
    require(read(folder/f'arm{a}.json') == item and item['design'] == index['design']
            and item['tape'] == digest(f) and item['bad'] == digest(bad), 'Tail signatures')
    with np.load(f, allow_pickle=False) as d:
        require(tuple(d['fields']) == run.FIELDS, 'Tail schema')
        rows, prefix = d['rows'], d['prefix']
        first, levels, begin = hits(rows, prefix)
        require(np.array_equal(first, d['first']) and int(sum(first < 99)) == item['lost'], 'All leaves')
    values = flags(rows)
    table = {(int(v[1]), int(v[0])): dict(zip(run.FIELDS, v, strict=True))
             for v in np.vstack([prefix, rows])}
    expected = {k for k, v in table.items() if not v['passed']}
    rejected = read(bad)
    require({(v['h'], v['tail']) for v in rejected} == expected and
            len(expected) == len(rejected) == item['failed'], 'Complete tail losses')
    reasons = Counter()
    for loss in rejected:
        row, v = table[loss['h'], loss['tail']], loss['check']
        require(loss['arm'] == a and not checked_node(v) and not v['active'] and
                all(row[k] == v['margin'][k] for k in run.MARGINS) and
                all(row[k] == v[k] for k in ('peak', 'E24', 'settlement', 'variance'))
                and row['carry_error'] == abs(v['parity']-v['E24']), 'Stored tail diagnostics')
        reasons.update(v['reasons'])
    gap, event, path_first = tail_match(folder, a, table, first)
    return dict(arm=a, n=len(rows), leaves=len(first), layers=levels, lost=item['lost'],
        failed=int(np.sum(values['passed'] == 0)), prefix_failed=int(np.sum(prefix[:, 2] == 0)),
        prefix_first=None if begin == 99 else begin, reasons=dict(reasons), event=event, matching=gap,
        matched_first=path_first, prefix_peak=float(prefix[:, 3].max()),
        peak=float(values['peak'].max()), settlement=float(values['settlement'].max()),
        carry=float(values['carry_error'].max()),
        **{k: float(values[k].min()) for k in (*run.MARGINS, 'E24', 'variance')})


def counts(groups):
    return {mode: aggregate([g for g in groups if g['mode'] == mode]) for mode in run.EXPECTED}


def prefix_overlap():
    """Economic innovation words shared with D development, not equality of endogenous states."""
    grid = run.new.trainer.grid
    bank = {}
    for h, a, sign, turns in grid.schedules():
        for series in turns.T:
            for step in grid.PLAN['steps_after']:
                bank.setdefault((a, h+step), set()).add((sign//2,)*h+tuple(series[:step]//2))
    audit = {}
    for mode, a, k, pair, _, tape in run.tasks():
        if mode == 'stress':
            continue
        words = tuple(np.r_[divmod(pair, 16), tape[0]]//2)
        entry = audit.setdefault(mode, dict(histories=0, any_hit=0, terminal=0, by_date={}))
        entry['histories'] += 1
        dates = [h for (arm, h), choices in bank.items() if a == arm and words[:h] in choices]
        entry['any_hit'] += int(bool(dates))
        entry['terminal'] += int(len(words) in dates)
        for h in dates:
            by = entry['by_date']
            by[str(h)] = by.get(str(h), 0)+1
    fixed = (PLAN['fixed']//2,)*PLAN['cut']+(PLAN['turn']//2,)
    reduced = {str(h): sum(sum(word[:64] == fixed for word in bank[a, h]) for a in ARMS)
               for h in range(65, 69)}
    return dict(panels=audit, tail=reduced)


def gate(bridges, groups, tails):
    return (all(t['passed'] for t in bridges)
            and all(g['failed'] == 0 and g['probe']['passed'] and g['parity'] <= RAW for g in groups)
            and all(t['lost'] == 0 for t in tails))


def validate(r):
    check_hashes(r, FILES)
    fit = r['fit']
    require(r['overlap'] == prefix_overlap(), 'Training word overlap')
    require(r['plan'] == PLAN and r['original'] == PLAN['C_policy'] and
            r['weights'] not in (r['original'], run.path.run.PLAN['weights']) and fit['training'] == 26168
            and [v['step'] for v in fit['steps']] == [1, 2, 3, 4] and len(fit['derivatives']) == 3,
            'D provenance')
    bridges, groups, tails, events = (r[k] for k in ('bridges', 'groups', 'tails', 'events'))
    by = {(v['mode'], v['arm']): v for v in groups}
    require(len(by) == len(groups) == 28 and set(by) == set(product(run.EXPECTED, ARMS))
            and len(bridges) == len(tails) == 7 and r['summary'] == counts(groups), 'D panel')
    for (mode, a), g in by.items():
        require(g['paths'] == run.EXPECTED[mode] and g['n'] == 66*g['paths'] and
                0 <= g['rejected'] <= min(g['paths'], g['failed']) and
                (g['first'] is None) == (not g['failed']) == (not g['rejected']) and
                (g['first'] is None or 3 <= g['first'] <= 68) and
                max(g['lag'], g['accounting']) < PLAN['identity'] and g['inventory'] == 0 and
                g['variance'] > 0 and 3 <= g['h'] <= 68 and g['probe']['case'] == 'D'
                and g['probe']['h']+3 == g['h'] and g['probe']['tag'] == g['tag']
                and abs(g['probe']['max_raw']-g['peak']) < PLAN['scalar_match']
                and (g['failed'] == 0) == (g['peak'] <= RAW and g['settlement'] <= SETTLE
                and min(g[k] for k in rp.MARGINS) > 0), 'Panel gate')
    paired = {(z['event'], z['arm']): z for z in events}
    require(len(events) == len(paired) == 21 and set(paired) == set(product(PLAN['known_ids'], ARMS))
            and sum(y['failed_C'] for y in events) == 6, 'Known comparison')
    # Prespecified prior failures on the two hash-pinned C archives. No D outcomes are prescribed.
    losses = {(964, 5): (1, 66), (964, 6): (1, 66), (965, 6): (1, 68),
              (1013, 5): (1, 68), (1013, 6): (2, 67)}
    for k, row in paired.items():
        require((row['failed_C'], row['first_C']) == losses.get(k, (0, None))
                and (row['peak_C'] > RAW) == (row['failed_C'] > 0)
                and 0 <= row['failed_D'] <= 66 and 3 <= row['h'] <= 68
                and (row['failed_D'] == 0) == (row['first_D'] is None)
                and (row['failed_D'] or row['peak_D'] <= RAW), 'Known event identity')
    lengths = r['by_release']
    require([g['length'] for g in lengths] == PLAN['lengths'] and
            all(g['paths'] == 7*16 and g['n'] == 7*16*66 for g in lengths), 'New switch lengths')
    overall = aggregate(lengths)
    require(all(overall[k] == r['summary']['switch'][k] for k in ('n', 'failed', 'rejected', 'first', 'peak')),
            'New switch subtotals')
    for a, b, t in zip(ARMS, bridges, tails, strict=True):
        require(a == b['arm'] == t['arm'] and b['opening'] == PLAN['opening'][a] and
                b['scaled'] <= run.new.t.PLAN['target'] and b['passed'] ==
                (b['scalar'] and all(not w['failed'] for w in b['layers'])), 'Bridge accounting')
        for h, w in zip(range(4), b['layers'], strict=True):
            require(w['h'] == h and w['n'] == 16**h and 0 <= w['failed'] <= w['n']
                    and 0 <= w['active'] <= (w['n'] if h < 2 else 0) and
                    (w['failed'] == 0) == (w['peak'] <= RAW and w['settlement'] <= SETTLE
                    and w['carry'] <= RAW and w['min_slack'] > 0
                    and (w['min_inactive'] is None or w['min_inactive'] > 0)
                    and (w['max_active'] is None or w['max_active'] <= RAW)), 'Bridge layers')
        panel = [paired[k, a] for k in PLAN['known_ids']]
        g = by['known', a]
        require(sum(z['failed_D'] for z in panel) == g['failed'] and
                sum(z['failed_D'] > 0 for z in panel) == g['rejected'] and
                max(z['peak_D'] for z in panel) == g['peak'] and
                min((z['first_D'] for z in panel if z['failed_D']), default=None) == g['first'], 'D events')
        n_first = sum(z['first'] for z in t['layers'])
        require(t['matched_first'] == paired[1013, a]['first_D'] and t['n'] == 4680 and t['leaves'] == 4096 and t['matching'] < PLAN['scalar_match']
                and t['failed'] == sum(z['failed'] for z in t['layers'])
                and (t['prefix_first'] is None) == (t['prefix_failed'] == 0)
                and 0 <= t['lost'] == (4096 if t['prefix_failed'] else n_first) <= 4096
                and (t['lost'] == 0) == (t['failed'] == t['prefix_failed'] == 0)
                and t['peak'] == max(z['peak'] for z in t['layers']) and t['collateral'] > 0
                and (t['failed'] == 0) == (t['peak'] <= RAW and t['settlement'] <= SETTLE
                and t['carry'] <= RAW and min(t[k] for k in (*run.MARGINS, 'E24')) > 0),
                'Conditional nodes and first losses')
        for h, w in zip(range(65, 69), t['layers'], strict=True):
            require(w['h'] == h and w['n'] == 8**(h-64) and 0 <= w['failed'] <= w['n']
                    and 0 <= w['first'] <= w['failed']*8**(68-h), 'Tail layers')
    require(r['n'] == sum(g['n'] for g in groups) == 67914 and r['bad'] == sum(g['failed'] for g in groups)
            and r['rejected'] == sum(g['rejected'] for g in groups)
            and r['lost'] == sum(t['lost'] for t in tails) and r['passed'] == gate(bridges, groups, tails),
            'Combined gate')
    return r


def report(base, lab, out, folder=None):
    sig = fingerprints(FILES)
    folder = folder or lab/'转向重解/验证'
    before = digest(folder/'index.json')
    index = read(folder/'index.json')
    m, meta, config = run.design(base, lab)
    require(config == read(folder/'design.json') and index['design'] == digest(folder/'design.json')
            and set(index['tails']) == set(map(str, ARMS)) and meta['model_change'] is False,
            'Design, start rules or frozen coefficients changed')
    bridges0 = bridges(folder, index, config)
    groups, events, paths = panels(m, folder, index, config)
    tails = [tail_tree(folder, index, a) for a in ARMS]
    require(before == digest(folder/'index.json') and config['freeze'] == digest(lab/'转向训练/freeze.json')
            and config['weights'] == digest(lab/'转向训练/weights.npy')
            and config['joint'] == digest(lab/'转向重解/联立/index.json'), 'Archive drift')
    lengths = [dict(length=h, **aggregate([p for p in paths if p['mode'] == 'switch' and p['event']//16 == h]))
               for h in PLAN['lengths']]
    result = validate(dict(sha256_lf=sig, plan=PLAN, overlap=prefix_overlap(), weights=meta['weights'],
        original=PLAN['C_policy'],
        archive=before, freeze=config['freeze'], tree_ledger=config['joint'], design=index['design'],
        fit={k: meta[k] for k in ('training', 'derivatives', 'steps', 'workers', 'probe')},
        bridges=bridges0, groups=groups, summary=counts(groups), events=events, tails=tails, by_release=lengths,
        n=index['n'], bad=index['failed'], rejected=sum(g['rejected'] for g in groups),
        lost=sum(t['lost'] for t in tails), passed=gate(bridges0, groups, tails)))
    return finish(private_directory(out), result, {'paths.csv': paths, 'matched.csv': events})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('base', 'lab', 'out', 'folder'):
        cli.add_argument('--'+arg, type=Path)
    cli.add_argument('--publish', action='store_true')
    args = vars(cli.parse_args())
    publish = args.pop('publish')
    if any(args.values()):
        require(all(args[k] for k in ('base', 'lab', 'out')), 'Use the complete frozen inputs')
        rec = report(**args)
        if publish:
            write_json(OUT, rec)
        elif OUT.exists():
            require(rec == read(OUT), 'Stored result differs. Preserve both.')
    else:
        require(not publish, 'Cannot publish without a complete replay')
        rec = validate(read(OUT))
    print('D gate', rec['passed'], 'suffixes', rec['n'], rec['bad'], 'lost leaves', rec['lost'])
