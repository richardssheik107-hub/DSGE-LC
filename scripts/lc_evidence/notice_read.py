"""Replay dated information sets. No root solving, refitting or data selection."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import contingent_audit as ca, notice_tree as nt
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

c, fa = nt.c, ca.fa
OUT = VERIFY/'lc_evidence_notice_read_20261223.json'
FILES = list(dict.fromkeys([*nt.FILES, *ca.FILES, Path(__file__).resolve()]))
TAGS = ['base_known']+[name+'_'+mode for name in ('regular', 'mica', 'both')
                      for mode in ('known', 'surprise')]
FIELDS = ['inv', 'physical', 'planned', 'q', 'q_mica', 'a_mica', 'spot', 'forward',
          'basis', 'c', 'hurry', 'window_used', 'temporary_mica', 'standby_cost',
          'active', 'toll', 'earmarked', 'client', 'forecast', 'premium', 'rush_gap']
PLAN = dict(solve=nt.PLAN, order=TAGS, fields=FIELDS, probe=[0, 15, 240, 255],
            lock_limit=1.e-12, loss=.15, slot=.20,
            scope='Two fixed initial signs. Unanticipated treatments are outside the date-0 '
                  'information set. Full date-1 dynamics and date-2 ledgers. Four date-2 '
                  'Euler probes with 16 successors each. No repeated event.')
LIMIT, CASH = nt.PLAN['limits']


def choices(m, v):
    """Expand all distinct triples into the 16 primitive sign configurations."""
    require(v.shape == (9, 26) and np.isfinite(v).all(), 'Stored controls')
    groups, ids = np.unique(m.eps[:, :3], axis=0, return_inverse=True)
    require(len(groups) == 8 and np.array_equal(groups, m.eps[::2, :3]) and
            (np.bincount(ids.ravel()) == 2).all() and np.all(m.prob == 1/16), 'Pairing')
    def unpack(rows):
        holding = m.base[m.hslice]+rows[:, 24:]
        return (1.+rows[:, :24])*m.positive_anchor, np.c_[holding, -holding.sum(1)]
    return unpack(v[:1]), unpack(v[1+ids.ravel()])


def tree(m, x, tag, v):
    today, tomorrow = choices(m, v)
    z = c.recover(m, x, *today, [0.]*3, 0.)
    y = m.successors(x, z)
    treatment = tag.split('_')[0]
    loss = PLAN['loss'] if treatment in ('mica', 'both') else 0.
    window = PLAN['slot']*m.c0.q if treatment in ('regular', 'both') else 0.
    child = c.recover(m, y[0], *tomorrow, [0., loss, 0.], window)
    require(np.array_equal(child['window'], np.full(16, window)) and
            np.all(child['availability'] == m.usable*np.array([1., 1.-loss, 1.])), 'Event inputs')
    return z, y, child


def information(tag, current, base):
    """Keep the recorded parent decision, even if the surprise lock is violated."""
    surprise = tag.endswith('_surprise')
    return ('base_known', base) if surprise else (tag, current)


def direct(m, x, z, future):
    """Eliminate order and ore multipliers using the information known before the event."""
    p, late = m.p, m.late
    y, child, flat, end = future
    top = ca.detail(m, x, z)
    one, two = ca.detail(m, y[0], child), fa.detail(m, flat, end)

    def factors(j):
        den = z['consumption'][0, j]
        a = m.prob*p.beta*(child['consumption'][:, j]/den)**(-p.gamma[j])
        b = np.outer(m.prob, m.prob).ravel()*p.beta**2*(end['consumption'][:, j]/den)**(-p.gamma[j])
        return a, b

    d, d2 = factors(2)
    first = (1-late)*one['gain']-late*one['prepaid']+p.adjustment_c*(child['c']-y[0, :, 5])
    order = (p.adjustment_c*(z['c'][0]-x[0, 5])+(1-late)*top['prepaid'][0]
             -d@first-late*(d2@two['gain']))
    w, w2 = factors(1)
    ore = top['pressure'][0]+m.kB*(top['end'][0]+w@one['end'])-w2@two['pressure']
    return dict(order=float(order), sc=float(ore[0]), mica=float(ore[1]))


def metrics(reports):
    return dict(n=len(reports), peak=max(r['peak'] for r in reports),
                settlement=max(r['settlement'] for r in reports),
                slack=min(r['floor'] for r in reports),
                cross=max(r['raw']['reduced_crosscheck'] for r in reports))


def passed(rec):
    groups = [rec[k] for k in ('now', 'event', 'terminal', 'probes')]
    return bool(rec['lock'] <= PLAN['lock_limit'] and
                max(map(abs, rec['direct'].values())) <= LIMIT and
                all(a['peak'] <= LIMIT and a['slack'] > 0. and a['settlement'] <= CASH for a in groups))


def levels(m, state, z, reports):
    book = ca.detail(m, state, z)
    values = dict(z, basis=z['forward']-z['spot'], window_used=book['window_used'],
                  temporary_mica=book['temporary'][:, 1],
                  forecast=[r['forecast'] for r in reports], premium=[r['premium'] for r in reports])
    return np.column_stack([values[k] for k in FIELDS])


def pack(tag, info, states, controls, reports, ledgers, stored):
    """Keep individual residuals, including every static terminal ledger, outside Git."""
    def add(date, i, x, raw, slack, settlement, peak):
        stored.append(dict(case=tag, date=date, index=i, info=info if date == 0 else tag,
                           state=json.dumps(x.tolist()), residuals=json.dumps(raw, allow_nan=False),
                           slack=slack, settlement=settlement, peak=peak))

    for date, rr in enumerate(reports):
        for j, r in enumerate(rr):
            i = j if date < 2 else PLAN['probe'][j]
            add(date, i, states[date][i], r['raw'], r['floor'], r['settlement'], r['peak'])
    for j, b in enumerate(ledgers):
        for i, x in enumerate(states[2+j]):
            add('ledger'+str(j+2), i, x, {k: float(v[i]) for k, v in b['errors'].items()},
                b['floor'][i], controls[2+j]['settlement_error'][i], b['peak'][i])


def replay(m, f, x, grids, stored, decisions):
    result = {}
    base, original = None, None
    for tag in TAGS:
        z, y, child = tree(m, x, tag, grids[tag])
        nxt = m.successors(y[0], child)
        flat = nxt.reshape(256, m.ns)
        end = f(flat)
        current = (y, child, flat, end)
        if tag == 'base_known':
            base = current
        info, believed = information(tag, current, base)
        lock = max(float(abs(grids[tag][0]-grids[info][0]).max()), float(abs(y-believed[0]).max()))
        now = ca.audit(m, x, z, y, believed[1])
        event = ca.audit(m, y[0], child, nxt, end)
        # The terminal G6 policy also has its original, stricter dedicated-line domain.
        terminal = fa.detail(m, flat, end)
        subset = {k: a[PLAN['probe']] for k, a in end.items()}
        follow = m.successors(flat[PLAN['probe']], subset)
        after = follow.reshape(-1, m.ns)
        g = f(after)
        last = fa.detail(m, after, g)
        probes = list(fa.branches(m, flat[PLAN['probe']], subset, follow, g,
                                  fa.detail(m, flat[PLAN['probe']], subset), last))
        pack(tag, info, [x, y[0], flat, after], [z, child, end, g], [now, event, probes],
             [terminal, last], stored)
        term = dict(n=len(flat), peak=float(terminal['peak'].max()), slack=float(terminal['floor'].min()),
                    settlement=float(abs(end['settlement_error']).max()))
        d = direct(m, x, z, believed)
        rec = dict(info=info, lock=lock, direct=d, now=metrics(now), event=metrics(event),
                   terminal=term, probes=metrics(probes))
        rec['passed'] = passed(rec)
        before = levels(m, x, z, now)
        cases = levels(m, y[0], child, event)
        if tag == 'base_known':
            original = cases
        for j, table in enumerate([before, cases]):
            for i, row in enumerate(table):
                decisions.append(dict(case=tag, date=j, index=i, **dict(zip(FIELDS, row, strict=True))))
        rec.update(today=before[0].tolist(), next_mean=(m.prob@cases).tolist(),
                   range_min=(cases-original).min(0).tolist(), range_max=(cases-original).max(0).tolist(),
                   on_rush=int(np.sum(cases[:, FIELDS.index('hurry')] > 0.)),
                   on_shift=int(np.sum(cases[:, FIELDS.index('temporary_mica')] > 0.)))
        print(tag, rec['passed'], max(rec[k]['peak'] for k in ('now','event','probes')), flush=True)
        result[tag] = rec
    return result


def signature(folder, role, index):
    rec = read(folder/'solve.json')
    check_hashes(rec, nt.FILES)
    require(rec['plan'] == nt.PLAN and rec['role'] == role and rec['index'] == index and
            rec['tree'] == digest(folder/'tree.npz') and list(rec['cases']) == TAGS, 'Solution mismatch')
    ref = c.mc.fw.inputs()[nt.PLAN['roles'][role]][0]
    return dict(solve=digest(folder/'solve.json'), tree=rec['tree'], g6=ref['policy'],
                correction=ref['frozen'], search={k: [v['ok'], v['peak']] for k,v in rec['cases'].items()})


def run(root, src, role, index, out):
    private_directory(out)
    source = signature(src, role, index)
    m, f = c.load(root, nt.PLAN['roles'][role])
    with np.load(src/'tree.npz', allow_pickle=False) as data:
        require(data.files == TAGS, 'Complete tree')
        grids = dict(data)
    x = m.base[None].copy()
    x[0, :4] += m.eps[index]*m.p.shock_scales
    stored, decisions = [], []
    result = dict(plan=PLAN, sha256_lf=fingerprints(FILES), source=source, role=role,
                  index=index, signs=m.eps[index].tolist(), anchor=[float(m.c0.q), float(m.c0.spot)])
    result['results'] = replay(m, f, x, grids, stored, decisions)
    require(source == signature(src, role, index), 'Solution changed during review')
    return finish(out, result, {'checks.csv': stored, 'choices.csv': decisions})


def validate(rec):
    check_hashes(rec, FILES)
    require(rec['plan'] == PLAN and not rec['persistent_policy'], 'Audit scope')
    expected = [f'{r}_{i}' for r in nt.PLAN['roles'] for i in nt.PLAN['initial']]
    require(list(rec['groups']) == expected, 'All roles and starts')
    count = 0
    for key, item in rec['groups'].items():
        role, index = key.rsplit('_', 1)
        source = item['source']
        require(item['index'] == int(index) and item['role'] == role and
                list(item['results']) == TAGS and list(source['search']) == TAGS, 'Treatment grid')
        ref = c.mc.fw.inputs()[nt.PLAN['roles'][role]][0]
        require(source['g6'] == ref['policy'] and source['correction'] == ref['frozen'] and
                all(len(s) == 64 for s in (source['tree'],source['solve'],item['audit'],
                                           *item['local_sha256'].values())), 'Archive links')
        base = item['results']['base_known']
        for tag, a in item['results'].items():
            require(a['info'] == ('base_known' if tag.endswith('_surprise') else tag) and
                    a['passed'] == passed(a) and 0 <= a['on_rush'] <= 16 and 0 <= a['on_shift'] <= 16 and
                    [a[k]['n'] for k in ('now','event','terminal','probes')] == [1,16,256,4], 'Node coverage')
            gap = np.subtract(a['next_mean'], base['next_mean'])
            require(len(gap) == len(FIELDS) == len(a['today']) and
                    np.all(gap >= np.array(a['range_min'])-1.e-12) and
                    np.all(gap <= np.array(a['range_max'])+1.e-12), 'Paired statistics')
            if a['passed'] and tag.endswith('_surprise'):
                require(np.max(abs(np.subtract(a['today'], base['today']))) < LIMIT, 'Look-ahead')
            count += int(a['passed'])
    require(rec['passed'] == count, 'Failure accounting')
    return rec


def collect(src, out, prefix):
    groups = {}
    for role in nt.PLAN['roles']:
        for i in nt.PLAN['initial']:
            label = f'{role}_{i}'
            home = out/label
            row = read(home/'audit.json')
            check_hashes(row, FILES)
            require(row['source'] == signature(src/(prefix+label), role, i) and row['plan'] == PLAN and
                    all(digest(home/k) == v for k, v in row['local_sha256'].items()), 'Private inputs')
            groups[label] = {k:v for k,v in row.items() if k not in ('plan','sha256_lf')}
            groups[label]['audit'] = digest(home/'audit.json')
    total = sum(a['passed'] for g in groups.values() for a in g['results'].values())
    return validate(dict(sha256_lf=fingerprints(FILES), plan=PLAN, groups=groups,
                         passed=total, persistent_policy=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root', type=Path)
    cli.add_argument('--src', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--prefix', default='预告A_')
    cli.add_argument('--role', choices=nt.PLAN['roles'])
    cli.add_argument('--index', type=int, choices=nt.PLAN['initial'])
    cli.add_argument('--collect', action='store_true')
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    if args.collect:
        summary = collect(args.src, args.out, args.prefix)
        print(summary['passed'], '/', len(TAGS)*len(summary['groups']))
        if args.publish:
            write_json(OUT, summary)
    else:
        require(args.root and args.role and args.index is not None and not args.publish, 'Batch inputs')
        label = f'{args.role}_{args.index}'
        run(args.root, args.src/(args.prefix+label), args.role, args.index, args.out/label)
