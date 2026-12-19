"""Replay the positive carry from saved decisions and primitive 16-way transitions."""
from dataclasses import replace
import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from model.dsge.residuals import evaluate
from model.dsge.state import Branch, next_state
from model.dsge.shocks import kernel
from . import carry_choice as c
from .record import check_hashes, digest, fingerprints, private_directory, read, require

d, s, PLAN = c.d, c.s, c.PLAN
FILES = [*c.FILES, Path(__file__).resolve()]


def unpack(m, state, u, close):
    # The packer has no inventory coordinate. Keep it explicitly here and in next_state.
    x = m.pack_state(replace(state, inventory_prev=0.))[None]
    a = c.controls(m, x, state.inventory_prev, close, u[None])
    return replace(s.frozen.unpack(m, a, 0), inventory=close)


def raw_node(m, state, choice, branches, active, retain=True, err=0.):
    raw = evaluate(state, choice, branches, m.p, PLAN['raw'])
    return inspect(m, state, choice, raw, active, retain, err)


def inspect(m, state, choice, raw, active, retain, err):
    rec = dict(passed=False, settlement=err, active=active, reasons=[])
    if raw['domain_errors']:
        rec['reasons'] = raw['domain_errors']
    else:
        require(len(raw['residuals']) == s.rp.PLAN['record_count'] and raw['branch_count'] == 16,
                'Equation coverage')
        margins = s.margins(state, choice, raw, m.p)
        g = margins.pop('inventory_gap')
        diag = raw['diagnostics']
        parity = (choice.spot + m.p.storage_linear + m.p.storage_quadratic*choice.inventory -
                  m.p.inventory_survival*choice.forward/choice.gross_rate)
        rec.update(E24=g, margin=margins, parity=parity, peak=raw['max_abs_residual'],
                   premium=diag['risk_premium'], variance=diag['variance_future_spot'],
                   worst=max(raw['residuals'], key=lambda k: abs(raw['residuals'][k])))
        if not raw['passed']:
            rec['reasons'].append(rec['worst'])
        if err > PLAN['settlement']:
            rec['reasons'].append('settlement')
        rec['reasons'].extend(k for k, v in margins.items() if v <= 0)
        if active:
            if choice.inventory <= 0 or abs(g) > PLAN['raw']:
                rec['reasons'].append('positive_I_or_E24')
        elif choice.inventory != 0 or g <= 0:
            rec['reasons'].append('zero_I_or_E24')
        # F/R follows from the unbound industrial hedging and bond conditions.
        if abs(parity-g) > PLAN['raw']:
            rec['reasons'].append('hedged_carry')
        rec['passed'] = not rec['reasons']
    if retain or not rec['passed']:
        rec.update(state=state.as_dict(), choice=choice.as_dict(), residuals=raw['residuals'])
    return rec


def check(fn, record):
    if 'controls' not in record:
        return dict(passed=False, reason=record.get('error', 'no decision'))
    m = fn.m
    u = np.array(record['controls'])
    h, y = c.split(u)
    level = h[-1]*m.c0.q
    loss = c.peak(fn(u))
    require(abs(loss-record['history'][-1]['size']) < PLAN['match'] and
            (loss <= PLAN['target']) == record['target'], 'Replayed 307 conditions')
    result = dict(passed=False, scaled=loss, end_ratio=h[-1])
    if level <= 0:
        return dict(**result, reason='nonpositive candidate in strict interior')
    law = kernel(m.p)
    state = replace(m.unpack_state(fn.x[0]), inventory_prev=fn.opening)
    choice = unpack(m, state, h[:-1], level)
    full = []
    first, second, states = {}, {}, {}
    _, nextx, b = fn.top(u)
    leafx = m.successors(nextx, b)
    for i, (prob, eps) in enumerate(law):
        first_state = next_state(state, choice, eps, m.p)
        x = m.pack_state(replace(first_state, inventory_prev=0.))
        require(first_state.inventory_prev == level and c.peak(x-nextx[i]) < PLAN['match'], 'First state')
        decision = unpack(m, first_state, y[i], 0.)
        full.append(Branch(prob, eps, first_state, decision))
        below = []
        for j, (pr, e) in enumerate(law):
            st = next_state(first_state, decision, e, m.p)
            require(st.inventory_prev == 0 and c.peak(m.pack_state(st)-leafx[i, j]) < PLAN['match'],
                    'First zero-inventory state')
            z, raw, err = s.frozen.at_point(m, st)
            below.append(Branch(pr, e, st, z))
            key = f'{i}_{j}'
            states[key] = st
            second[key] = inspect(m, st, z, raw, False, False, err)
        first[str(i)] = raw_node(m, first_state, decision, below, False)
    current = raw_node(m, state, choice, full, True)
    target = max(second, key=lambda k: second[k].get('peak', np.inf))
    probe, _ = s.au.wealth_cross.scalar(m, states[target])
    if 'peak' in second[target]:
        require(abs(second[target]['peak']-probe['max_raw']) < PLAN['match'], 'Worst-state scalar check')
    ok = record['target'] and all(r['passed'] for r in [current, *first.values(), *second.values()])
    result.update(current=current, first=first, second=second, scalar=dict(key=target, **probe), passed=ok)
    return result


def run(base, root, source, parent, solves, out):
    m, old = d.header(base, root, source)
    sig = fingerprints(FILES)
    idx = read(solves/'index.json')
    check_hashes(idx, c.FILES)
    require(idx['policy'] == old['policy'], 'B identity')
    files = {}
    dest = private_directory(out)
    t = monotonic()
    for name, fn, _, meta in c.design(m, parent):
        require(digest(solves/name) == idx['files'][name], 'Solution bytes')
        rec = read(solves/name)
        check_hashes(rec, c.FILES)
        require(all(rec[k] == v for k, v in meta.items()), 'Initial grid')
        try:
            result = check(fn, rec)
        except (FloatingPointError, OverflowError, ZeroDivisionError, ValueError) as e:
            result = dict(passed=False, reason=str(e))
        d.dump(dest/name, dict(**meta, **result))
        files[name] = digest(dest/name)
        print(name, round(monotonic()-t, 1), result['passed'], result.get('reason'),
              result.get('end_ratio'), result.get('current', {}).get('reasons'),
              [sum(not b['passed'] for b in result.get(g, {}).values()) for g in ('first', 'second')], flush=True)
    require(idx['files'].keys() == files.keys() and sig == fingerprints(FILES), 'Audit identity')
    d.dump(dest/'index.json', dict(sha256_lf=sig, files=files, policy=idx['policy'],
                                  solves=digest(solves/'index.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('base', 'root', 'source', 'parent', 'solves', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
