"""Frozen, matched T6 inventory experiments. Each case is an independent policy.

No path is dropped because of a failure. Incomplete samples never produce
moments. Complete samples failing raw tolerances are explicitly diagnostic.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import stock_adjust_audit as au, stock_adjust_linear as lin
from .record import (VERIFY, check_hashes, close, digest, finish, fingerprints, private_directory,
                     read, require, write_json)

op, sa, sc = au.op, au.sa, lin.sc
OUT = VERIFY/'lc_evidence_stock_adjust_paths_20261222.json'
FILES = list(dict.fromkeys([*au.FILES, op.OUT, *lin.FILES, lin.OUT, Path(__file__).resolve()]))
PLAN = dict(design=['O114', 'inventory1', 'inventory4'], factors=[0., sa.MAIN, 4.],
            kernel=16, months=69, order=6, matched_seed=202612205301, matched=32,
            extra_seed=202612227601, extra=8, direct=[0, 34, 68],
            limit=1e-8, settlement=1e-12,
            note='Matched polynomial T6. One is the declared contrast. Four is an ex post '
                 'follow-up after the linear panel. Extra paths check numerical replication '
                 'only. Report all failures, label incomplete or nonpassing comparisons.')


def tapes():
    yield 'impact', np.arange(16)[:, None]
    for tag in ('matched', 'extra'):
        seed = PLAN[tag+'_seed']
        yield tag, np.random.default_rng(seed).integers(16, size=(PLAN[tag], PLAN['months']))


def stats(series, paths):
    ordered = sorted(series, key=lambda row: (row['path'], row['t']))
    require([(r['path'], r['t']) for r in ordered] ==
            [(i, j) for i in range(paths) for j in range(69)], 'Missing time or path')
    values = {k: np.array([r[k] for r in ordered]).reshape(paths, 69)
              for k in ('spot', 'q', 'physical', 'inv', 'earmarked', 'client')}
    close(float(abs(values['physical']-values['inv']-values['earmarked']-values['client']).max()), 0., 1e-11)
    result = {}
    for name, (first, last) in lin.PLAN['windows'].items():
        span = slice(first-1, last+1)
        levels = [values[k][:, span] for k in ('spot', 'q', 'physical')]
        p, q, s = sc.growth(*levels)
        n = last-first
        r = sc.scores(p, q, s)
        sd = np.linalg.norm(sc.center(p), axis=1)
        r.update(sd_p=float(np.linalg.norm(sd)/np.sqrt(paths*n)),
                 sd_q=float(np.linalg.norm(sc.center(q))/np.sqrt(paths*n)),
                 sd_s=float(np.linalg.norm(sc.center(s))/np.sqrt(paths*n)),
                 peak=float(abs(p).max()),
                 parts=sc.contributions(p, s, levels[2], values['inv'][:, span]),
                 inventory_output=float(np.mean(levels[2]/levels[1])),
                 free_output=float(np.mean(values['inv'][:, span]/levels[1])))
        each = [sc.scores(p[i:i+1], q[i:i+1], s[i:i+1]) for i in range(paths)]
        r['path_range'] = {k: [min(a[k] for a in each), max(a[k] for a in each)]
                           for k in ('pq', 'ps', 'qs', 'sd_ratio')}
        result[name] = r
    return result


def inventory(base, e):
    data = list(sc.stock.surveys.panels(base, e/'库存口径/正式'))
    result = {}
    for name, dates, q, _, stock in data:
        require(len(q) == len(stock) == len(dates) == sc.PLAN['panels'][name], 'Survey calendar')
        result[name] = float(np.mean(stock/q))
        if name.startswith('weekly'):
            result[name.replace('weekly', 'common')] = float(np.mean(stock[-17:]/q[-17:]))
    return result


def outcome(v):
    passed = all(t['passed'] == t['requested'] for t in v['groups'].values())
    prices = all(r['absolute'] <= PLAN['limit'] for r in v['direct'])
    return bool(passed and prices and [r['t'] for r in v['direct']] == PLAN['direct'])


def one(factor, folder, out):
    private_directory(out)
    path = folder/'order6.npz'
    if factor == 0:
        require(digest(path) == read(op.OUT)['weights']['6'], 'Baseline T6 fingerprint')
        m = op.jets.load(path)
        mod = op.replay()
    else:
        m = sa.engine(factor).load(path)
        mod = au.replay()
    f = op.au.rat.Frozen(m, False)
    direct, series, full = [], [], []
    record = dict(plan=PLAN, factor=factor, policy=digest(path), sha256_lf=fingerprints(FILES),
                  groups={}, direct=direct)
    for name, indices in tapes():
        batch = []
        # The replayer expands 16x16 orders on path 0 only for the name 'anchor'.
        tag = 'anchor' if name == 'matched' else name
        r = mod.follow(m, f, tag, 1., indices, batch, direct)
        record['groups'][name] = r
        if name != 'impact' and r['audited'] == indices.size and r['minimum_slack'] > 0:
            r['windows'] = stats(batch, len(indices))
            r['diagnostic_only'] = bool(r['passed'] != r['requested'])
        full.extend(dict(group=name, path=i, signs=json.dumps(line.tolist())) for i, line in enumerate(indices))
        for row in batch:
            row['raw'] = json.dumps(row['raw'], allow_nan=False)
            row['tag'] = name
        series.extend(batch)
        print(factor, name, r['passed'], r['requested'], r['peak'], flush=True)
    record['all_pass'] = outcome(record)
    return finish(out, record, {'rows.csv': series, 'tapes.csv': full})


def validate(v):
    check_hashes(v, FILES)
    lin.validate(read(lin.OUT))
    require(v['plan'] == PLAN and list(v['runs']) == PLAN['design'], 'Wrong design')
    require(set(v['inventory_output']) == set(lin.ALIASES) and
            min(v['inventory_output'].values()) > 0, 'Observed inventories')
    for (name, r), factor in zip(v['runs'].items(), PLAN['factors'], strict=True):
        require(r['factor'] == factor and len(r['policy']) == 64 and
                r['all_pass'] == outcome(r) and all(row['branches'] == 256 for row in r['direct']) and
                list(r['groups']) == ['impact', 'matched', 'extra'], 'Policy coverage')
        require(r['local_sha256']['tapes.csv'] == v['runs']['O114']['local_sha256']['tapes.csv'],
                'Different shock tapes')
        for tag, indices in tapes():
            g = r['groups'][tag]
            require(g['requested'] == indices.size == g['attempted'] + g['after_stop'] and
                    g['attempted'] == g['audited'] + g['domain_stops'] == g['passed'] + g['failed_rows'] and
                    bool(g['failed_rows']) == bool(g['failed_paths']) == (g['first'] is not None),
                    'Dropped observations')
            if g['passed'] == indices.size:
                require(g['peak'] <= PLAN['limit'] and g['resource'] <= PLAN['limit'] and
                        g['settlement'] <= PLAN['settlement'] and g['minimum_slack'] > 0, 'Raw gate')
            available = tag != 'impact' and g['audited'] == indices.size and g['minimum_slack'] > 0
            require(('windows' in g) == available, 'Unreported or partial moments')
            if available:
                require(g['diagnostic_only'] == (g['passed'] != indices.size) and
                        list(g['windows']) == list(lin.PLAN['windows']), 'Conditional reporting')
                for a in g['windows'].values():
                    close(a['ps'], sum(a['parts']), 1e-11)
                    close(a['sd_s']/a['sd_q'], a['sd_ratio'], 1e-11)
                    require(a['inventory_output'] > a['free_output'] > 0 and a['sd_p'] > 0 and
                            max(abs(a[k]) for k in ('pq', 'ps', 'qs')) <= 1., 'Stock or growth')
    require(v['runs']['O114']['policy'] == read(op.OUT)['weights']['6'] and
            len(set(u['policy'] for u in v['runs'].values())) == 3, 'Reused policy')
    return v


def combine(base, e, root):
    runs = {}
    for name in PLAN['design']:
        path = root/name
        r = read(path/'audit.json')
        check_hashes(r, FILES)
        require(r['plan'] == PLAN and set(r['local_sha256']) == {'tapes.csv', 'rows.csv'} and
                all(digest(path/k) == h for k, h in r['local_sha256'].items()), 'Archive')
        runs[name] = {k: t for k, t in r.items() if k not in ('sha256_lf', 'plan')}
    return validate(dict(plan=PLAN, sha256_lf=fingerprints(FILES), runs=runs,
                         inventory_output=inventory(base, e)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for k in ('base', 'e', 'root'):
        cli.add_argument('--'+k, type=Path, required=True)
    cli.add_argument('--case', choices=[*PLAN['design'], 'publish'], required=True)
    args = cli.parse_args()
    if args.case == 'publish':
        write_json(OUT, combine(args.base, args.e, args.root))
    else:
        factor = PLAN['factors'][PLAN['design'].index(args.case)]
        folder = args.e/'产线政策' if factor == 0 else args.root/f'政策{int(factor)}'
        one(factor, folder, args.root/args.case)
