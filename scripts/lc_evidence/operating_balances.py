"""Rebuild the physical accounts of archived R7 paths without invoking a policy.

The CSV holds a realized sequence, not the conditional mean of the next spot.
Read pricing residuals as diagnostics only. Conditional prices require all signs.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import common_seven as seven, reserved
from .record import (VERIFY, check_hashes, digest, fingerprints, finish,
                     private_directory, read, require, rows, write_json)

SOURCES = dict(R26='参照七阶同路径', O114='产线冻结', R116='改排七阶冻结')
FILES = [*seven.FILES, Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_operating_balances_20261220.json'
PLAN = dict(models=list(SOURCES), rule='R7', limit=1e-8, settle=1e-12, identity=1e-11,
            seed=seven.PLAN['seed'], paths=32, months=69, basis='F(t)-P(t)',
            note='Archived R7 trajectories. Exclude lower/Taylor impact rules. '
                 'E22 and E27 are archived raw residuals, not measured risk premia.')
FINANCIAL = ['E22.futures_I', 'E22.futures_D', 'E22.futures_F_subgradient',
             'E26.futures_market', 'E26.inherited_futures_market',
             'E27.premium_decomposition_redundant_audit']
GROUPS = dict(impact=16, anchor=8, initial_0=8, initial_1=8, **{'initial_1.5': 8},
              stress=17, fresh=32, turn_34=8, turn_54=8)


def inputs(base, e, name):
    path = seven.core.files(base, e)[PLAN['models'].index(name)].with_name('order7.npz')
    source = e/SOURCES[name]
    rec = read(source/'audit.json')
    meta = read(path.with_suffix('.json'))
    if name == 'O114':
        seven.op.validate(rec)
        groups = dict(impact=rec['impact']['R7'], **rec['paths'])
        key = rec['weights']['7']
        m = seven.op.jets.sr.Starts(seven.op.jets.CASE)
        require(meta['case'] == seven.op.jets.CASE, 'Operating weights')
    else:
        check_hashes(rec, seven.FILES)
        require(rec['plan'] == seven.PLAN and rec['kind'] == name, 'Archive scope')
        groups, key = rec['paths'], rec['policy']
        if name == 'R26':
            case = seven.rr.guard.choose()
            require(meta['case'] == case, 'Reserve weights')
            m = reserved.Reserved(**case)
        else:
            rule = seven.rev.rule
            require(meta['case'] == rule.CASE, 'Revision weights')
            m = rule.Revised(rule.CASE)
    require(meta['order'] == 7 and key == meta['policy_sha256'] == digest(path), 'Policy')
    with np.load(path, allow_pickle=False) as data:
        m.base = data['base']
    require(m.base.shape == (m.ns,) and np.array_equal(m.prob, np.ones(16)/16), 'Kernel')
    signature = dict(weights=key, archive=digest(source/'audit.json'))
    for filename in ('observations.csv', 'tapes.csv'):
        sha = digest(source/filename)
        require(sha == rec['local_sha256'][filename], filename)
        signature[filename] = sha
    return m, groups, signature


def accounts(m, x, z):
    """Gross physical goods include contracted lots. Do not add those lots to own sales."""
    p = m.p
    a, e, tau = p.inventory_survival, m.e, m.tau
    due = x[19]
    next_due = (1-m.late)*z['c'] + m.late*x[5]
    locked = e*next_due/a
    fresh = (1-e)*due
    q, A, K = z['q'], z.get('active'), x[6] + x[9:11] @ p.ramp_weights
    toll = tau*(fresh+locked)
    mix = toll-m.theta*q
    urgent = max(0., m.share*(z['ds']+fresh)-a*x[18])
    cost = m.u*urgent**2 + m.xi*mix**2
    if 'revision' in z:
        r = z['revision']
        cost += m.before_k*(m.h*(r-x[17])**2+(q-r)**2)
    else:
        cost += m.k*(q-x[17])**2
    gaps = dict(stock=z['physical']-z['inv']-z['client']-z['earmarked'],
                supply=q+a*x[18]+e*due-z['ds']-due-z['physical'],
                own_route=z['own']+a*x[18]-z['ds']-(1-tau)*fresh-z['inv']-z['earmarked'],
                client_route=z['toll']-tau*fresh-z['client'],
                earmarked=a*z['earmarked']-(1-tau)*e*next_due,
                client=a*z['client']-tau*e*next_due,
                production=q-z['own']-z['toll'], toll=z['toll']-toll,
                due=z['due']-due, capacity=z['capacity']-K, hurry=z['U']-m.u*urgent,
                fee=z['fee']+.5*p.m_bar*np.exp(x[1])-z['spot']-m.xi*mix,
                expenses=z['extra']-cost/2)
    if A is not None:
        run = p.alpha_q*q*(q/A)**m.b/(1+m.b)
        activate = m.cscale*A*(A/K)**(m.eta-1)/m.eta
        gaps.update(lines=z['line_expense']-run-activate-.5*m.chi*(A-x[20])**2/K,
                    investment=z['dJ']-m.change*(z['j']-x[8]))
    if 'revision' in z:
        gaps['revision'] = m.h*(r-x[17])-(q-r)
    return gaps


def transition(m, x, z, y, sign):
    dep = 1-m.p.depreciation
    expected = np.r_[x[:4]*m.p.shock_persistence+m.eps[sign]*m.p.shock_scales,
                     z['q'], z['c'], dep*(x[6]+x[10]), x[8], z['j'], x[7], dep*x[9],
                     z['forward'], z['planned'], z['inv'], (1-m.late)*z['c']+m.late*x[5]]
    if 'active' in z:
        expected = np.r_[expected, z['active']]
    # Bonds and hedge decisions are absent from the archived traces.
    return dict(transition=max(abs(np.r_[y[:11], y[16:]]-expected)),
                carry=m.p.inventory_survival*(z['client']+z['earmarked'])-m.e*y[19])


def load_tapes(source, name):
    tapes = {}
    for r in rows(source/'tapes.csv'):
        group, i = r['group'], int(r['path'])
        key = group, i
        require(key not in tapes, 'Duplicate tape')
        tapes[key] = float(r['initial']), json.loads(r['tape'])
    if name == 'O114':  # Impact signs were enumerated directly in operating_paths.
        tapes.update({('impact', i): (1., [i]) for i in range(16)})
    expected = {(g, i) for g, n in GROUPS.items() if name != 'R26' or g == 'fresh'
                for i in range(n)}
    require(set(tapes) == expected, 'Tape coverage')
    fresh = seven.core.draw()
    for (g, i), (initial, signs) in tapes.items():
        k = float(g.split('_')[1]) if g.startswith('initial_') else 1.
        require(initial == k and len(signs) == (1 if g == 'impact' else 69)
                and all(0 <= s < 16 for s in signs), 'Tape')
        if g == 'fresh':
            require(np.array_equal(signs, fresh[i]), 'Random history')
        if g == 'impact':
            require(signs == [i], 'Impact order')
    return tapes


def raw_checks(row):
    raw = json.loads(row['raw'])
    if row['error']:
        require(row['error'] == raw['message'] and row['valid'] == 'False', 'Domain')
        return False, None
    peak = max(abs(v) for v in raw.values())
    require(np.isfinite(list(raw.values())).all() and peak == float(row['peak'])
            and abs(raw[row['binding']]) == peak and raw['settlement'] == float(row['settlement'])
            and raw['E38.final_resources_redundant_audit'] == float(row['resource']), 'Raw record')
    valid = (peak <= PLAN['limit'] and float(row['floor']) > 0
             and abs(raw['settlement']) <= PLAN['settle'])
    require(row['valid'] == str(valid), 'Path gate')
    return valid, max(abs(raw[k]) for k in FINANCIAL)


def recount(base, e, name, output):
    m, groups, signature = inputs(base, e, name)
    source = e/SOURCES[name]
    tapes = load_tapes(source, name)
    require(set(groups) == {g for g, i in tapes}, 'Path groups')
    previous, stopped = {}, set()
    stats = {g: dict(attempted=0, passed=0, domain_stops=0, links=0) for g in groups}
    maxima, basis, pricing = {}, [], []
    fields = seven.rr.FIELDS if name == 'R26' else seven.op.FIELDS
    if name == 'R116':
        fields = [*fields, 'revision']
    with (source/'observations.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            g = r['tag']
            if name == 'O114':
                if g in {f'T{n}' for n in range(2, 8)}:
                    continue
                if g == 'R7':
                    g = 'impact'
            i, t, sign = (int(r[k]) for k in ('path', 't', 'sign'))
            key, st = (g, i), stats[g]
            scale, tape = tapes[key]
            require(key not in stopped and sign == tape[t], 'Path stopped or wrong sign')
            x = np.array(json.loads(r['state']))
            z = {k: float(r[k]) for k in fields}
            require(x.shape == (m.ns,) and np.isfinite(x).all() and
                    np.isfinite(list(z.values())).all(), 'Levels')
            gaps = accounts(m, x, z)
            if t == 0:
                require(key not in previous, 'Repeated initial')
                start = m.base.copy()
                start[18] *= scale
                start[:4] += m.eps[sign]*m.p.shock_scales
                gaps['initial'] = max(abs(start-x))
            else:
                require(key in previous and previous[key][0]+1 == t, 'Missing link')
                gaps.update(transition(m, *previous[key][1:], x, sign))
                st['links'] += 1
            previous[key] = t, x, z
            valid, fin = raw_checks(r)
            st['attempted'] += 1
            st['passed'] += int(valid)
            if fin is None:
                stopped.add(key)
                st['domain_stops'] += 1
            else:
                pricing.append(fin)
            for k, val in gaps.items():
                require(np.isfinite(val), 'Nonfinite account')
                maxima[k] = max(maxima.get(k, 0.), float(abs(val)))
            b = z['forward']-z['spot']
            if g == 'fresh':
                basis.append(b)
            worst = max(gaps, key=lambda k: abs(gaps[k]))
            output.append(dict(case=name, group=g, path=i, t=t, sign=sign, valid=valid,
                               basis=b, pricing_residual=fin, worst=worst, gap=abs(gaps[worst])))
    require(set(tapes) == set(previous) and all(k in stopped or previous[k][0]+1 == len(v[1])
            for k, v in tapes.items()), 'Unexplained truncation')
    for g, s in stats.items():
        ref = groups[g]
        require(all(s[k] == ref[k] for k in ('attempted', 'passed', 'domain_stops'))
                and s['attempted']+ref['after_stop'] == ref['requested']
                and s['passed']+ref['failed_rows'] == s['attempted'], 'Counts')
    result = dict(inputs=signature, counts=stats, maxima=maxima,
                  pricing_peak=max(pricing, default=None), fresh_basis=dict(
                      n=len(basis), mean=float(np.mean(basis)), low=min(basis), high=max(basis)))
    print(name, sum(s['attempted'] for s in stats.values()), max(maxima.values()),
          result['pricing_peak'], result['fresh_basis'], flush=True)
    return result


def validate(v):
    check_hashes(v, FILES)
    require(v['plan'] == PLAN and list(v['cases']) == PLAN['models'], 'All R7 cases')
    for name, s in v['cases'].items():
        groups = {'fresh'} if name == 'R26' else set(GROUPS)
        require(set(s['counts']) == groups, 'Coverage')
        for group, row in s['counts'].items():
            n = GROUPS[group]
            total = n if group == 'impact' else n*69
            require(0 <= row['passed'] <= row['attempted'] <= total
                    and 0 <= row['domain_stops'] <= min(n, row['attempted']-row['passed'])
                    and (row['domain_stops'] or row['attempted'] == total)
                    and row['links'] == row['attempted']-n, 'Path accounting')
        keys = {'stock', 'supply', 'own_route', 'client_route', 'earmarked', 'client',
                'production', 'toll', 'due', 'capacity', 'hurry', 'fee', 'expenses',
                'initial', 'transition', 'carry'}
        if name != 'R26':
            keys.update(['lines', 'investment'])
        if name == 'R116':
            keys.add('revision')
        require(set(s['maxima']) == keys and all(0 <= x <= PLAN['identity']
                for x in s['maxima'].values()), 'Physical balance')
        b = s['fresh_basis']
        require(b['n'] == s['counts']['fresh']['attempted'] and b['low'] <= b['mean'] <= b['high']
                and s['pricing_peak'] is not None and np.isfinite(s['pricing_peak'])
                and all(len(sha) == 64 for sha in s['inputs'].values()), 'Diagnostics')
    return v


def run(base, e, out, name=None):
    private_directory(out)
    sig, data = fingerprints(FILES), []
    cases = {k: recount(base, e, k, data) for k in ([name] if name else SOURCES)}
    v = dict(sha256_lf=sig, plan=PLAN, cases=cases)
    check_hashes(v, FILES)
    if name is None:
        validate(v)
    return finish(out, v, {'balances.csv': data})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'e', 'out'):
        cli.add_argument('--'+key, type=Path, required=True)
    cli.add_argument('--name', choices=list(SOURCES))
    cli.add_argument('--publish', action='store_true')
    a = cli.parse_args()
    require(not (a.name and a.publish), 'Only publish all cases')
    result = run(a.base, a.e, a.out, a.name)
    if a.publish:
        write_json(OUT, validate(result))
