"""Replay current R7 decisions and all successor state fields at archived switch nodes.

Each row uses its own archived current state. Propagate one step only, then compare
to the actual next row selected by the taped sign. Do not re-evaluate child policy
decisions, re-fit coefficients or substitute failed paths.
"""
import argparse
import csv
from itertools import islice
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np

from . import operating_switch_check as check
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

OUT = VERIFY/'lc_evidence_switch_transition_20261220.json'
FILES = [*check.FILES, check.OUT, Path(__file__).resolve()]
STATES = ['z0', 'z1', 'z2', 'z3', 'q_prev', 'commitment_prev', 'mature',
          'construction_0', 'construction_1', 'ramp_0', 'ramp_1',
          'bond_W', 'bond_I', 'bond_D', 'position_I', 'position_D',
          'old_forward', 'planned_prev', 'inv_prev', 'due', 'active_prev']
PLAN = dict(rule='R7', batch=32, tolerance=check.PLAN['identity'], states=STATES,
            finance=STATES[11:16], kernel=16,
            note='Re-evaluate all saved decisions on every visited prefix. Compare all 21 '
                 'state fields on each realized transition and verify all 16 financial '
                 'inheritances per node. Not a second evaluation of the future residuals.')


def maxima(names, x):
    return dict(zip(names, map(float, x), strict=True))


def replay(m, policy, name, group, initial, tape, stream, failures):
    """Restore all path links even when paths shared a prefix. Keep first states separate."""
    n, T = tape.shape
    labels = [*check.fields(name), 'chosen']
    root = np.tile(m.base, (16, 1))
    root[:, 18] *= initial
    root[:, :4] += check.SIGNS*m.p.shock_scales
    expected = np.tile(root, (n, 1, 1))
    clock, stopped = np.zeros(n, dtype=int), np.zeros(n, dtype=bool)
    current, link = np.zeros(len(labels)), np.zeros(21)
    first, financial, domain = 0., 0., 0.
    distinct = transitions = branches = stops = errors = violations = 0
    limit = PLAN['tolerance']
    it = iter(stream)
    while block := list(islice(it, PLAN['batch'])):
        x = np.asarray([json.loads(r['state']) for r in block], dtype=float)
        saved = np.asarray([[float(r[k]) for k in labels] for r in block])
        require(x.shape == (len(block), 21) and np.isfinite(x).all() and
                np.isfinite(saved).all(), 'Saved levels')
        z = policy(x)
        actual = np.column_stack([z[k] for k in labels])
        y = m.successors(x, z)
        financial_controls = np.column_stack((z['next_bonds'][:, :3], z['h'][:, :2]))
        require(actual.shape == saved.shape and np.isfinite(actual).all() and
                y.shape == (len(block), 16, 21) and np.isfinite(y).all() and
                financial_controls.shape == (len(block), 5) and np.isfinite(financial_controls).all(),
                'Policy and successor arrays')
        choice_gap = abs(saved-actual)
        wiring = abs(y[:, :, 11:16]-financial_controls[:, None, :]).max(axis=(1, 2))
        current = np.maximum(current, choice_gap.max(axis=0))
        financial = max(financial, float(wiring.max()))
        for i, row in enumerate(block):
            ids = json.loads(row['paths'])
            t, sign = int(row['t']), int(row['sign'])
            require(0 <= t < T and 0 <= sign < 16 and len(set(ids)) == len(ids) > 0 and
                    all(type(j) is int and 0 <= j < n for j in ids) and
                    np.all(clock[ids] == t) and not stopped[ids].any() and
                    np.all(tape[ids, t] == sign), 'Chronology, paths and signs')
            inherited = abs(expected[ids, sign]-x[i]).max(axis=0)
            if t:
                link = np.maximum(link, inherited)
                transitions += len(ids)
                branches += 1
            else:
                first = max(first, float(inherited.max()))
            extra = 0.
            if row['cause'] == 'domain':
                raw = json.loads(row['raw'])
                stored = np.asarray(raw['successors'])
                require(raw['message'] and stored.shape == (16, 21) and np.isfinite(stored).all(),
                        'Missing stop witness')
                extra = float(abs(stored-y[i]).max())
                domain = max(domain, extra)
                stopped[ids] = True
                stops += 1
            else:
                # The next row selects its own sign, not the current sign.
                expected[ids] = y[i]
            if max(choice_gap[i].max(), inherited.max(), wiring[i], extra) > limit:
                errors += 1
                violations += len(ids)
                failures.append(dict(model=name, group=group, t=t, paths=row['paths'], sign=sign,
                                     state=row['state'], archive_cause=row['cause'],
                                     decision=json.dumps(maxima(labels, choice_gap[i])),
                                     inherited=json.dumps(maxima(STATES, inherited)),
                                     financial=float(wiring[i]), stop=extra))
            distinct += 1
            clock[ids] += 1
    require(np.all((clock == T) | stopped) and np.all(clock > 0), 'Truncated path')
    return dict(distinct=distinct, attempted=int(clock.sum()), stopped=int(stopped.sum()),
                stop_nodes=stops, generated=16*distinct, transitions=transitions,
                transition_nodes=branches, decisions=maxima(labels, current), links=maxima(STATES, link),
                initial=first, wiring=financial, stop_children=domain,
                finance_max=float(link[11:16].max()), decision_max=float(current.max()),
                transition_max=float(link.max()), failed_nodes=errors, failed_rows=violations)


def table(m, policy, name, folder, group, initial, tape, record, failures):
    path = folder/(group+'.csv')
    require(check.file_sha(path) == record['digest'] and
            digest(path.with_suffix('.json')) == record['report'], 'Changed switch archive')
    with path.open(encoding='utf-8-sig', newline='') as handle:
        result = replay(m, policy, name, group, initial, tape, csv.DictReader(handle), failures)
    return dict(digest=record['digest'], **result)


def validate(v):
    check_hashes(v, FILES)
    ref = check.validate(read(check.OUT))
    design = check.design()
    require(v['plan'] == PLAN and list(v['cases']) == list(ref['cases']), 'Scope')
    errors = 0
    for name, case in v['cases'].items():
        src = ref['cases'][name]
        require(case['policy'] == src['policy'] and list(case['groups']) == list(design), 'Policy')
        for group, r in case['groups'].items():
            baseline = src['groups'][group]
            n = len(design[group][1])
            require(all(r[k] == baseline[k] for k in ('digest', 'distinct', 'attempted', 'stopped'))
                    and r['stop_nodes'] == r['distinct']-baseline['checked_nodes'] and
                    r['generated'] == 16*r['distinct'] and r['transitions'] == r['attempted']-n and
                    r['transition_nodes'] == r['distinct']-len(set(design[group][1][:, 0])) and
                    0 <= r['failed_nodes'] <= min(r['failed_rows'], r['distinct']) and
                    r['failed_rows'] <= r['attempted'], 'Coverage or identity failure')
            require(list(r['decisions']) == [*check.fields(name), 'chosen'] and
                    list(r['links']) == STATES and
                    r['finance_max'] == max(r['links'][k] for k in PLAN['finance']) and
                    r['decision_max'] == max(r['decisions'].values()) and
                    r['transition_max'] == max(r['links'].values()), 'Missing field')
            gaps = [*r['decisions'].values(), *r['links'].values(), r['initial'],
                    r['wiring'], r['stop_children']]
            require(all(math.isfinite(q) and q >= 0 for q in gaps) and
                    bool(r['failed_rows']) == bool(r['failed_nodes']) == (max(gaps) > PLAN['tolerance'])
                    and (r['stopped'] or r['stop_children'] == 0), 'Incorrect replay verdict')
            errors += r['failed_nodes']
    require(v['failure_rows'] == errors and v['matched'] == (errors == 0), 'Aggregate')
    if 'local_sha256' in v:
        require(set(v['local_sha256']) == ({'failures.csv'} if errors else set()) and
                all(check.valid_hash(x) for x in v['local_sha256'].values()), 'Witness archive')
    return v


def run_case(base, e, name, src, cases, failures):
    folder = e/('转向'+name)
    require(digest(folder/'start.json') == src['start'] and digest(folder/'audit.json') == src['audit'],
            'Changed original run')
    path, m, f, mod = check.source.locked.open_model(base, e, name)
    header = read(folder/'start.json')
    require(digest(path) == src['policy'] == header['policy'] and header['name'] == name and
            list(mod.FIELDS) == header['fields'] == check.fields(name) and
            np.array_equal(m.base, header['initial']) and np.array_equal(m.eps, check.SIGNS) and
            np.array_equal(m.prob, np.full(16, 1/16)), 'Frozen model')
    groups = {}
    start = monotonic()
    for g, (b, tape) in cases.items():
        row = table(m, f, name, folder, g, b, tape, src['groups'][g], failures)
        groups[g] = row
        print(name, g, row['distinct'], row['decision_max'], row['transition_max'],
              row['finance_max'], row['failed_nodes'], round(monotonic()-start, 1), flush=True)
    require(digest(path) == src['policy'], 'Weights changed')
    return dict(policy=src['policy'], groups=groups)


def run(base, e, out):
    ref = check.validate(read(check.OUT))
    cases = check.design()
    private_directory(out)
    result = dict(plan=PLAN, sha256_lf=fingerprints(FILES), cases={})
    failures = []
    for name, src in ref['cases'].items():
        result['cases'][name] = run_case(base, e, name, src, cases, failures)
    result.update(matched=not failures, failure_rows=len(failures))
    validate(result)
    return finish(out, result, {'failures.csv': failures} if failures else {})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'e', 'out'):
        cli.add_argument('--'+key, type=Path, required=True)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    result = run(args.base, args.e, args.out)
    if args.publish:
        write_json(OUT, result)
