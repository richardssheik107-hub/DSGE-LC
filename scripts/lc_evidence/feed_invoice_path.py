"""Replay linear invoice stress signs on the original frozen nonlinear policies.

Subtract storage only in a separate accounting column. Preparation, payment,
price and every subsequent decision remain those of the signed policy.
"""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import feed_invoice_bound as bound
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

cost, fs = bound.cost, bound.cost.fs
OUT = VERIFY/'lc_evidence_feed_invoice_path_20261223.json'
FILES = [*bound.FILES, bound.OUT, cost.OUT, Path(__file__).resolve()]
PLAN = dict(keys=fs.RULES, common=[1]*10+[3]*8+[11, 9], branches=16,
            limit=fs.ft.a.PLAN['limit'], settlement=fs.ft.a.PLAN['settlement'],
            selection='Exploratory. First negative linear lower bound net of storage and a '
                      'common 20-month stress. Signs minimize the terminal linear bill only. '
                      'No fee is removed from the model. No frequency interpretation.')


def paths(item):
    q = np.asarray(item['terms'])
    low = item['ref']-item['storage']-np.abs(q).sum(axis=1).cumsum()
    crossing = np.flatnonzero(low < 0.)
    require(len(crossing) > 0, 'Linear crossing')
    for tag, n in [('crossing', int(crossing[0])+1), ('common', len(PLAN['common']))]:
        # Row zero is the *last* innovation. On a zero load choose +1.
        signs = np.where(q[:n] > 0., -1, 1)[::-1]
        tape = ((signs+1)//2) @ np.array([8, 4, 2, 1])
        if tag == 'common':
            require(tape.tolist() == PLAN['common'], 'Common history')
        yield tag, tape.tolist(), float(low[n-1])


def replay(m, policy, key, tag, tape, linear):
    rows = []
    engine = fs.ft.a.driver(6).au.replay()
    g = engine.follow(m, policy, tag, 1., np.array([tape]), rows, [])
    n = len(tape)
    require(len(rows) == n and [r['sign'] for r in rows] == tape and
            [r['t'] for r in rows] == list(range(n)) and not any(r['error'] for r in rows),
            'All states required for the comparison')
    x = np.asarray([json.loads(r['state']) for r in rows])
    z = policy(x)
    future = policy(m.successors(x, z).reshape(-1, m.ns))
    values, shadow = cost.margin(m, z, future)
    bill = values[:, cost.FIELDS.index('gap')]
    bare = bill-m.charge_store
    for field in ('point_price', 'advance_price', 'spot'):
        close(abs(z[field]-[r[field] for r in rows]).max(), 0., 1.e-11)
    # Rebuild the discounted payment per unit *due*, independent of the split
    # into urgent cost, storage, loss, time and covariance columns.
    sdf = m.p.beta*(future['consumption'][:, 2].reshape(n, 16)
                    / z['consumption'][:, 2, None])**(-m.p.gamma[2])
    saved = (sdf*future['point_price'].reshape(n, 16)).mean(axis=1)
    close(abs(z['advance_price']/m.loss-saved-bill/m.loss).max(), 0., 1.e-12)
    local = [dict(key=key, tag=tag, month=i+1, sign=r['sign'], state=r['state'],
                  valid=r['valid'], peak=r['peak'], floor=r['floor'], settlement=r['settlement'],
                  advance=z['advance_price'][i], expected_discounted_point=saved[i],
                  gap=bill[i], without_fee=bare[i]) for i, r in enumerate(rows)]
    summary = dict(tape=tape, n=n, passed=int(g['passed']), peak=float(g['peak']),
                   floor=float(min(r['floor'] for r in rows)),
                   settlement=float(max(r['settlement'] for r in rows)),
                   state_link=float(g['state_link']), shadow=float(shadow.max()),
                   linear_endpoint=linear, min_gap=float(bill.min()), last_gap=float(bill[-1]),
                   min_without_fee=float(bare.min()), last_without_fee=float(bare[-1]),
                   negative=int((bare < 0.).sum()))
    return summary, local


def validate(v):
    check_hashes(v, FILES)
    linear = bound.validate(read(bound.OUT))['cases']
    prior = cost.validate(read(cost.OUT))['cases']
    require(v['plan'] == PLAN and list(v['cases']) == list(fs.RULES), 'Scope')
    for k, rec in v['cases'].items():
        require(all(rec[j] == prior[k][j] for j in ('policy', 'correction'))
                and list(rec['paths']) == ['crossing', 'common'], 'Frozen input')
        for tag, tape, low in paths(linear[k]):
            a = rec['paths'][tag]
            require(a['tape'] == tape and a['n'] == len(tape) == a['passed'] and
                    0. <= a['peak'] <= PLAN['limit'] and 0. <= a['state_link'] <= PLAN['limit'] and
                    0. <= a['shadow'] <= PLAN['limit'] and a['floor'] > 0. and
                    0. <= a['settlement'] <= PLAN['settlement'], 'Original acceptance criteria')
            close(a['linear_endpoint'], low, 1.e-12)
            for which in ('min', 'last'):
                close(a[which+'_gap']-a[which+'_without_fee'], linear[k]['storage'], 1.e-12)
            require(a['min_gap'] <= a['last_gap'] and 0 <= a['negative'] <= len(tape)
                    and (a['negative'] > 0) == (a['min_without_fee'] < 0.), 'Extrema')
    return v


def run(root, out):
    private_directory(out)
    linear = bound.validate(read(bound.OUT))['cases']
    v = dict(plan=PLAN, sha256_lf=fingerprints(FILES), cases={})
    table = []
    for key in fs.RULES:
        m, policy, sha, change = fs.rule(root, key)
        require(np.array_equal(m.eps, list(product([-1, 1], repeat=4))), 'Sign index')
        rec = v['cases'][key] = dict(policy=sha, correction=change, paths={})
        for tag, tape, low in paths(linear[key]):
            a, rows = replay(m, policy, key, tag, tape, low)
            rec['paths'][tag] = a
            table.extend(rows)
            print(key, tag, a['passed'], a['peak'], a['last_without_fee'], flush=True)
        require(sha == digest(root/'原料随机'/key/'order6.npz') and
                (not change or change == digest(root/'原料投影政策'/key/'rule.npz')), 'Policy digest')
    return finish(out, validate(v), {'invoice_paths.csv': table})


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    summary = run(args.root, args.out)
    if args.publish:
        write_json(OUT, summary)
