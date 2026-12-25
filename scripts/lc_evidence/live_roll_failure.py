"""#412. Read saved #411 decisions only. No solver or policy correction."""
import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from . import live_roll_report as report
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

run = report.run
DOC = ROOT/'references/lc_evidence_live_roll_failure_20261225.json'
P = read(DOC)
T = P['tolerances']
OUT = VERIFY/DOC.name
FILES = [*report.FILES, DOC, Path(__file__).resolve()]
OWNERS = 'WID'
require(run.P['cases'] == P['cases'] and T['budget'] == run.op.T['raw']
        and T['transfer'] == run.op.T['settlement'], 'Same experiment')


def maxabs(x):
    return float(np.max(abs(x)))


def settlement(x, spot):
    # Worker owns no contract. F clears the two recorded positions.
    h = x[:, 14:16]
    signed = np.column_stack((np.zeros(len(x)), h, -h.sum(1)))
    return signed, signed*(spot-x[:, 16])[:, None]


def payments(m, x, z):
    """E33 at face value. New contracts bring no cash at origination."""
    p = m.p
    old = np.column_stack((x[:, 11:14], -x[:, 11:14].sum(1)))
    h, paid = settlement(x, z['spot'])
    advance = m.e*((1.-m.late)*z['c']+m.late*x[:, 5])/p.inventory_survival
    fresh = (1.-m.e)*x[:, 19]
    # Strip out custody from the prepaid invoice. Only D pays the carrying bill.
    invoice = (z['spot']*z['ds'] + z['point_price']*fresh +
               (z['advance_price']-p.storage_linear)*advance)
    costs = z['cq']+z['cj']+z['storage']+z['adjustment']+z['extra']
    net = np.column_stack((z['w']*z['nw'],
                           invoice-z['w']*z['q']/p.al-costs,
                           z['pb']*z['yb']-invoice-p.storage_linear*advance-z['w']*z['nd']-z['ac'],
                           np.zeros(len(x))))-z['consumption']
    q = z['bond_price'][:, None]
    require(q.min() > 0., 'Bond prices')
    rebuilt = (old + net + paid)/q
    return old, h, paid, net, rebuilt


def layer_name(j, depth):
    require(0 <= j <= depth, 'Layer')
    return 'root' if not j else 'leaf' if j == depth else 'dynamic'


def breakdown(old, net, q, payout, reported, floor, carried):
    """Account for terminal debt at fixed controls. Neither diagnostic re-solves the tree."""
    without = (old+net)/q-floor
    replay = without+payout/q
    gap = reported-floor
    require(maxabs(q*(replay-gap)) <= T['budget'], 'Face-value ledger mismatch')
    accumulated = (carried+payout)/q
    return gap, without, replay-accumulated, accumulated


def count(a):
    return int(np.count_nonzero(a))


def layer(t, x, v, j, d, carried, next_x, bound):
    m = t.m
    z = t.allocation(x, v)
    old, h, paid, net, rebuilt = payments(m, x, z)
    q = z['bond_price'][:, None]
    b = z['next_bonds']
    now = v[:, m.npositive:m.npositive+2]
    new_h = np.column_stack((np.zeros(len(x)), now, -now.sum(1)))
    ledger = run.check.risk.book.detail(t, x, z)
    margins = {k: val for k, val in ledger['margins'].items() if k not in ('urgency', 'inv')}
    low = float(min(val.min() for val in margins.values()))
    room = q[:, 0]*b[:, 3] - m.p.collateral_bar*np.exp(x[:, 3])*z['spot']*abs(new_h[:, 3])
    wealth = old[:, 3]+paid[:, 3]
    error = dict(budget=maxabs((rebuilt-b)*q), settlement=maxabs(paid.sum(1)),
                 clearance=maxabs(b.sum(1)), positions=maxabs(new_h[:, 1:]-z['h']),
                 collateral=maxabs(room-margins['collateral']))
    if next_x is not None:
        nxt = next_x.reshape(len(x), 8, m.ns)
        raw = m.successors(x, z)
        delta = raw-np.repeat(nxt, 2, axis=1)
        delta[:, ::2, 3] += 2*m.p.shock_scales[3]
        error.update(transition=maxabs(delta), bond_link=maxabs(nxt[:, :, 11:14]-b[:, None, :3]),
                     h_link=maxabs(nxt[:, :, 14:16]-now[:, None, :]),
                     quote_link=maxabs(nxt[:, :, 16]-z['forward'][:, None]))
    require(all(np.isfinite(k) for k in error.values()), 'Nonfinite controls')
    debt = breakdown(old[:, :3], net[:, :3], q, paid[:, :3], b[:, :3],
                     np.array(m.p.debt_floors), carried)
    gap, without, without_all, accumulated = debt
    hits = []
    violations = {k: count(val <= 0.) for k, val in margins.items() if val.min() <= 0.}
    if wealth.min() <= 0.:
        violations['wealth'] = count(wealth <= 0.)
    for i, owner in enumerate(OWNERS):
        require(maxabs(gap[:, i]-margins['debt_'+owner]) <= T['transfer'], 'Floor identity')
        bad = gap[:, i] <= 0.
        loss = paid[:, i] < 0.
        held = abs(h[:, i])
        new = abs(new_h[:, i])
        anyheld = abs(h).max(1)
        first = int(gap[:, i].argmin())
        old_gap = old[:, i]-m.p.debt_floors[i]
        tol = T['near_label']
        rec = dict(owner=owner, nodes=len(x), breaches=count(bad), old_breach=count(old_gap <= 0.),
                   carried_violation=count(bad & (old_gap <= 0.)),
                   rebuilt_disagree=count(bad != (rebuilt[:, i] <= m.p.debt_floors[i])),
                   loss=count(bad & loss), rescue_once=count(bad & loss & (without[:, i] > 0.)),
                   rescue_tree=count(bad & (without_all[:, i] > 0.)),
                   negative_tree=count(bad & (accumulated[:, i] < 0.)),
                   above_near=count(bad & (held > bound+tol)),
                   any_above_near=count(bad & (anyheld > bound+tol)),
                   new_above_near=count(bad & (new > bound+tol)),
                   own_at_near=count(abs(held-bound) <= tol), any_at_near=count(abs(anyheld-bound) <= tol),
                   new_at_near=count(abs(new-bound) <= tol),
                   bad_at_near=count(bad & (abs(held-bound) <= tol)),
                   short_loss=count(bad & loss & (h[:, i] < 0.)), long_loss=count(bad & loss & (h[:, i] > 0.)))
        rec.update(argmin=first, start=old[first, i], net=net[first, i], settlement=paid[first, i],
                   accumulated=accumulated[first, i], minimum=gap[first, i], bond_price=q[first, 0],
                   new_face=b[first, i], without_now=without[first, i], without_tree=without_all[first, i],
                   position=h[first, i], fresh=new_h[first, i], forecast=x[first, 16], spot=z['spot'][first])
        hits.append(rec)
    return hits, accumulated, error, violations, (low, float(wealth.min()), float(room.min()))


def inspect(t, folder, a, expected, bound):
    d = a['depth']
    require(digest(folder/'solution.npz') == a['artifact'], 'Decision archive')
    with np.load(folder/'solution.npz', allow_pickle=False) as h:
        x = [h[f'x{j}'] for j in range(d+1)]
        v = [h[f'v{j}'] for j in range(d+1)]
    require(maxabs(x[0][0]-expected) <= T['inheritance'], 'Different rolling state')
    carried = np.zeros((1, 3))
    detail, status, peaks, minima = [], [], {}, []
    for j, (s, u) in enumerate(zip(x, v)):
        require(s.shape == (8**j, 27) and u.shape == (8**j, t.nu), 'Complete tree')
        hits, prev, errors, violations, low = layer(t, s, u, j, d, carried, x[j+1] if j < d else None, bound)
        carried = np.repeat(prev, 8, axis=0) if j < d else None
        role = layer_name(j, d)
        detail.extend(dict(layer=j, stage=role, **r) for r in hits)
        status.extend((role, j, k, n) for k, n in violations.items())
        for k, value in errors.items():
            peaks[k] = max(peaks.get(k, 0.), value)
        minima.append(low)
    strict, wealth, collateral = np.min(minima, axis=0)
    bad = {k: float(val) for k, val in zip(('strict', 'wealth', 'collateral'),
                                           (strict, wealth, collateral)) if val <= 0.}
    recorded = a['check']
    require(bad.keys() == recorded['bad'].keys() and
            all(abs(v-recorded['bad'][k]) < T['inheritance'] for k, v in bad.items()) and
            abs(min(strict, wealth, collateral)-recorded['minimum']) < T['inheritance'] and
            bool(bad) == bool(status), '411 margin disagreement')
    accepted = not bad and not recorded['failed'] and a['limit'] <= T['budget']
    require(accepted == a['accepted'], '411 gate disagreement')
    require(all(e <= (T['budget'] if k == 'budget' else T['transfer'] if k in ('settlement','clearance')
                      else T['inheritance']) for k,e in peaks.items()) or
            (not accepted and recorded['failed']), 'Independent account verification')
    return detail, status, peaks, x[1].copy()


def classify(tags):
    return 'overlap' if len(tags) == 2 else 'path' if 'path' in tags else 'sibling'


def walk(draws, visit, pilot):
    """Stop at first failure. A missing pilot sibling is pending, never a failed solution."""
    tags, paths, pending = {}, [], 0
    for group, tapes in draws.items():
        if pilot and group != 'modal':
            continue
        for rep, tape in enumerate(tapes):
            prefix = ''
            for j, k in enumerate(tape):
                if group == 'modal' and rep == 0 and j in run.P['checkpoints']:
                    for q in range(8):
                        if q == k:
                            continue
                        trial = prefix+str(q)
                        if visit(trial, pilot) is None:
                            pending += 1
                        else:
                            tags.setdefault(trial, set()).add('sibling')
                prefix += str(k)
                passed = visit(prefix, False)
                tags.setdefault(prefix, set()).add('path')
                if not passed:
                    break
            paths.append(dict(group=group, rep=rep, final=prefix, completed=int(passed)))
    return {p: classify(c) for p, c in tags.items()}, paths, pending


def batch(rows):
    countable = ('nodes', 'breaches', 'old_breach', 'carried_violation', 'rebuilt_disagree', 'loss', 'rescue_once',
                 'rescue_tree', 'negative_tree', 'above_near', 'any_above_near', 'new_above_near',
                 'own_at_near', 'any_at_near', 'new_at_near', 'bad_at_near', 'short_loss', 'long_loss')
    return {k: sum(z[k] for z in rows) for k in countable}


def aggregate(nodes, signatures, cohort):
    chosen = [e for seq in nodes.values() for e in (seq if cohort == 'all_tries' else [seq[-1]])]
    rows = [e for e in chosen if cohort in ('all_tries','all') or
            (cohort == 'path' and signatures[e['prefix']] != 'sibling') or
            (cohort == 'sibling_only' and signatures[e['prefix']] == 'sibling')]
    bad = [r for r in rows if not r['accepted']]
    names, layers, stages, first, reasons = (Counter() for _ in range(5))
    for r in bad:
        violations = r['status']
        names.update(sorted({k for _, _, k, _ in violations}))
        layers.update(sorted({str(j) for _, j, _, _ in violations}))
        stages.update(sorted({stage for stage, _, _, _ in violations}))
        if violations:
            first[str(min(v[1] for v in violations))] += 1
        reasons.update([k for k in ('exception','economic','numeric') if r[k]])
    result = dict(total=len(rows), failed=len(bad), types=dict(reasons), constraints=dict(names),
                  layers=dict(layers), stages=dict(stages), first_layer=dict(first),
                  terminal_only=sum({q[0] for q in r['status']} == {'leaf'} for r in bad),
                  numeric_only=sum(r['numeric'] and not r['economic'] for r in bad))
    if cohort != 'all_tries':
        result['debt'] = {}
        for s in ('root', 'dynamic', 'leaf'):
            all_rows = [u for r in rows for u in r['details'] if u['stage'] == s]
            result['debt'][s] = {k: batch([u for u in all_rows if u['owner'] == k]) for k in OWNERS}
    return result


def audit_case(study, archive, index, version, certified, pilot, tables, hashes):
    t, base, draws, _ = run.prepare(study, index, version)
    d, mode, _ = P['cases'][index]
    folder = archive/f'c{index}'
    quota = run.op.gate.quota
    bound = t.m.c0.q*quota.limits.sizes()[('near', quota.P['size'])]
    require(t.mode == mode and (mode == 'free' or abs(bound-t.volume) < T['transfer']),
            'Near quantity units')
    nodes = {}
    descendants = {'': (t.origin, t.state(base)[1])}
    peaks = {}

    def visit(prefix, optional):
        if prefix in nodes:
            return bool(nodes[prefix][-1]['accepted'])
        parent, states = descendants[prefix[:-1]]
        current = states[int(prefix[-1])]
        attempts = []
        for seed in ('subtree', 'anchor'):
            here = folder/prefix/seed
            file = here/'audit.json'
            if optional and not file.exists():
                return None
            a = read(file)
            require((a['index'], a['prefix'], a['depth'], a['seed'], a['parent'], a['anchor'],
                     a['policy']) == (index, prefix, d, seed, parent, t.origin, t.artifact) and
                    a['sha256_lf'] == hashes, 'Source, policy or prefix mismatch')
            saved = 'artifact' in a
            if saved:
                detail, status, errors, next_states = inspect(t, here, a, current, bound)
                for k, value in errors.items():
                    peaks[k] = max(peaks.get(k, 0.), value)
            else:
                require('error' in a and not a['accepted'], 'Undocumented solve error')
                detail, status = [], []
            numeric = bool(saved and (a['check']['failed'] or a['limit'] > T['budget']))
            attempts.append(dict(prefix=prefix, seed=seed, accepted=int(a['accepted']),
                                 exception=int(not saved), economic=int(bool(status)), numeric=int(numeric),
                                 error=a.get('error', ''), artifact=a.get('artifact', ''), audit=digest(file),
                                 details=detail, status=status))
            if a['accepted']:
                descendants[prefix] = (a['artifact'], next_states)
                break
        nodes[prefix] = attempts
        return bool(attempts[-1]['accepted'])

    tags, paths, pending = walk(draws, visit, pilot)
    require(set(tags) == set(nodes), 'Unclassified path')
    attempts = [e for seq in nodes.values() for e in seq]
    rootset = {key: bool(seq[-1]['accepted']) for key, seq in nodes.items() if tags[key] != 'sibling'}
    evidence = hashlib.sha256(''.join(sorted(z['audit'] for z in attempts)).encode()).hexdigest()
    if not pilot:
        files = {p.parent for p in folder.glob('*/*/audit.json')}
        require(files == {folder/r['prefix']/r['seed'] for r in attempts}, 'Unassigned attempts')
        require(certified['unique'] == len(nodes) and certified['tries']['tries'] == len(attempts) and
                certified['tries']['digest'] == evidence, '411 attempt coverage')
        for p in paths:
            s, = [x for x in certified['scenarios'] if x['role'] == p['group']]
            q = s['records'][p['rep']]
            require(q['failure'] == (None if p['completed'] else len(p['final'])), 'Tape stop mismatch')
    for a in attempts:
        io = dict(index=index, role=tags[a['prefix']], final=int(a is nodes[a['prefix']][-1]))
        tables['tries.csv'].append(dict(**io, **{k: v for k,v in a.items() if k not in ('details','status')},
                                        violations='|'.join(f'{stage}:{j}:{name}:{n}' for stage,j,name,n in a['status'])))
        tables['margins.csv'].extend(dict(**io, prefix=a['prefix'], seed=a['seed'], **u) for u in a['details'])
    tables['traces.csv'].extend(dict(index=index, **p) for p in paths)
    cohort = {g: aggregate(nodes, tags, g) for g in ('all_tries','all','path','sibling_only')}
    modal = {p for r in paths if r['group'] == 'modal'
             for p in (r['final'][:i+1] for i in range(len(r['final'])))}
    cohort['modal'] = aggregate({p: nodes[p] for p in sorted(modal)}, tags, 'path')
    def diagnosis(attempt):
        fields = ('exception', 'numeric', 'economic', 'error')
        return tuple(attempt[k] for k in fields), {z[:3] for z in attempt['status']}
    confirmed = sum(len(seq) == 2 and not seq[-1]['accepted'] and
                    diagnosis(seq[0]) == diagnosis(seq[1]) for seq in nodes.values())
    footprint = dict(tries=len(attempts), unique=len(nodes), extra_tries=len(attempts)-len(nodes),
                     same_failed_class=confirmed,
                     recovered=sum(len(seq) == 2 and seq[-1]['accepted'] for seq in nodes.values()),
                     overlap=sum(k == 'overlap' for k in tags.values()), pending=pending)
    require(cohort['path']['total']+cohort['sibling_only']['total'] == len(nodes) and
            cohort['all']['failed'] == sum(not seq[-1]['accepted'] for seq in nodes.values()),
            'Prefix count')
    finished = {g: dict(total=len(tapes), completed=sum(p['completed'] for p in paths if p['group'] == g))
                for g,tapes in draws.items() if not pilot or g == 'modal'}
    return dict(index=index, case=P['cases'][index], traces=finished, source_digest=evidence,
                counts=footprint, maxima=peaks, **cohort), rootset


def compare(free, near):
    common = set(free) & set(near)
    return dict(common=len(common), both_ok=sum(free[k] and near[k] for k in common),
                both_failed=sum(not free[k] and not near[k] for k in common),
                near_only_ok=sum(not free[k] and near[k] for k in common),
                free_only_ok=sum(free[k] and not near[k] for k in common))


def validate(obj):
    require(not obj['pilot'] and [r['index'] for r in obj['cases']] == list(range(4)), 'Complete run')
    check_hashes(obj, [*FILES, report.OUT])
    parent = report.validate(read(report.OUT))
    for case in obj['cases']:
        c = case['counts']
        original = parent['cases'][case['index']]
        require(case['case'] == original['case'] and c['unique'] == original['unique']
                and case['source_digest'] == original['tries']['digest']
                and c['tries'] == original['tries']['tries']
                and c['recovered'] == original['tries']['fallback']
                and case['all_tries']['types'].get('exception', 0) == original['tries']['exceptions']
                and c['unique']-original['tries']['solved'] == case['all']['failed'],
                'Published #411 anchors')
        require(c['pending'] == 0 and c['tries'] == case['all_tries']['total'] and
                c['unique'] == case['path']['total']+case['sibling_only']['total'] == case['all']['total']
                and case['all']['failed'] == case['path']['failed']+case['sibling_only']['failed']
                and c['extra_tries']-c['recovered'] == case['all']['failed'], 'Failure reconciliation')
        for group in ('path', 'sibling_only', 'all', 'all_tries', 'modal'):
            sub = case[group]
            require(sum(sub['first_layer'].values()) == sub['types'].get('economic', 0)
                    and sub['terminal_only'] <= sub['failed'] <= sub['total'], 'Classified outcomes')
        for key in ('total','failed'):
            require(case['modal'][key] <= case['path'][key], 'Modal overlap')
        for phase, owners in case['all']['debt'].items():
            for owner, row in owners.items():
                require(row['rebuilt_disagree'] == 0 and row['rescue_once'] <= row['loss'] <= row['breaches']
                        and row['short_loss']+row['long_loss'] == row['loss'], f'Bonds {phase} {owner}')
    return obj


def execute(study, archive, dest, version, pilot, publish):
    require(not (pilot and publish) and not archive.resolve().is_relative_to(ROOT), 'Protected inputs')
    tables = {k+'.csv': [] for k in ('tries','margins','traces')}
    sources = fingerprints(run.FILES)
    files = FILES.copy()
    if not pilot:
        reference = report.validate(read(report.OUT))
        files.append(report.OUT)
    cases, roots = [], {}
    for i in range(2 if pilot else 4):
        cert = None if pilot else reference['cases'][i]
        case, roots[i] = audit_case(study, archive, i, version, cert, pilot, tables, sources)
        cases.append(case)
        print('Audit', i, case['counts'], case['all']['failed'], case['all']['constraints'],
              case['all']['layers'], flush=True)
    pairs = {str(P['cases'][i][0]): compare(roots[i], roots[i+1]) for i in range(0,len(cases),2)}
    obj = dict(id=P['id'], pilot=pilot, sha256_lf=fingerprints(files), cases=cases, common_prefix=pairs)
    if not pilot:
        validate(obj)
    target = finish(private_directory(dest), obj, tables)
    if publish:
        write_json(OUT, target)
    elif not pilot:
        require(read(OUT) == target, 'Archive replay')
    return target


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('study','archive','dest'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--version', choices=['A','B'], default='B')
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--public', action='store_true')
    a = p.parse_args()
    execute(a.study, a.archive, a.dest, a.version, a.pilot, a.public)
