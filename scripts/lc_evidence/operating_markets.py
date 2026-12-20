"""Two fixed calendars on archived seventh-order paths. No solver or historical rows."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import common_seven as seven
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, rows, write_json)

SOURCES = dict(R26='参照七阶同路径', O114='产线冻结', R116='改排七阶冻结')
LINE = VERIFY/'lc_evidence_line_aligned_20261220.json'
NATIONAL = VERIFY/'lc_evidence_operating_moments_20261220.json'
OUT = VERIFY/'lc_evidence_operating_markets_20261220.json'
FILES = [*seven.FILES, LINE, NATIONAL, Path(__file__).resolve()]
PLAN = dict(cases=list(SOURCES), seed=202612205301, paths=32, months=69, order='R7', tag='fresh',
            windows=dict(three=[37, 63], national=[35, 62]), start='2020-01', inclusive=True,
            note='Within-path centered monthly log differences. Average sample covariances before '
                 'normalization for pooled scores. Dispersion describes separately normalized paths. '
                 'Periods overlap. No market fit, independent replication or causal test.')
KEYS = ['P', 'now_Q', 'lag_Q', 'cov', 'K', 'R']


def targets():
    """Public summaries only. No survey operating rate used as an active-line share."""
    a = read(LINE)
    require([a['plan']['first'], a['plan']['end'] - 1] == PLAN['windows']['three']
            and a['plan']['main'] == [3, .12], 'Chart window')
    main, = (r['target'] for r in a['scenarios'] if [r['px'], r['pt']] == a['plan']['main'])
    price, = (r for r in a['restriction']['full'] if r['rule'] == 0 and r['key'] == 'full')
    b = read(NATIONAL)['windows']['all']['empirical']
    require(price['n'] == 27 and b['n'] == 28, 'Target length')
    # cq and cl use Var(q), not sd(p)sd(q). National Cov(p,l) is absent.
    return dict(three=dict(main, cov=price['cov'], autocorr=[price['autocorr']]*2),
                national=dict(P=[b['p']]*2, lag=[b['l']]*2, now_Q=[b['cq']/b['p']]*2,
                              lag_Q=[b['cl']/b['l']]*2))


def panel(data, tape, running):
    """Index every fresh row by (path, date). Do not discard failed observations."""
    names = ['spot', 'q', 'capacity'] + (['active'] if running else [])
    z = {k: np.full(tape.shape, np.nan) for k in names}
    seen = np.zeros(tape.shape, bool)
    for r in data:
        if r['tag'] != 'fresh':
            continue
        i, t = int(r['path']), int(r['t'])
        require(0 <= i < len(tape) and 0 <= t < tape.shape[1] and not seen[i, t]
                and int(r['sign']) == tape[i, t], 'Duplicate, sign or row index')
        require(r['valid'] == 'True' and not r['error'] and float(r['floor']) > 0
                and 0 <= float(r['peak']) <= 1e-8 and abs(float(r['settlement'])) <= 1e-12,
                'Failed fresh observation, comparison withheld')
        seen[i, t] = True
        for key in names:
            z[key][i, t] = float(r[key])
    require(seen.all() and all(np.isfinite(a).all() and a.min() > 0 for a in z.values()),
            'Incomplete or nonpositive levels')
    if running:
        require(np.all((z['q'] < z['active']) & (z['active'] < z['capacity'])), 'Q < A < K')
    return z


def archive(e, name):
    src = e/SOURCES[name]
    rec = read(src/'audit.json')
    if name == 'O114':
        seven.op.validate(rec)
        key = rec['weights']['7']
    else:
        check_hashes(rec, seven.FILES)
        require(rec['plan'] == seven.PLAN and rec['kind'] == name, 'Wrong archive')
        key = rec['policy']
        if name == 'R26':
            require(key == read(seven.rr.OUT)['support']['weights']['7'], 'Reference policy')
    s = rec['paths']['fresh']
    require(s['passed'] == s['requested'] == s['attempted'] == PLAN['paths']*PLAN['months']
            and not s['failed_rows'] and not s['after_stop'], 'Incomplete fresh archive')
    hashes = rec['local_sha256']
    tape = np.random.default_rng(PLAN['seed']).integers(16, size=(PLAN['paths'], PLAN['months']))
    ids = [r for r in rows(src/'tapes.csv', hashes['tapes.csv']) if r['group'] == 'fresh']
    require(len(ids) == len(tape) and all(int(r['path']) == i and float(r['initial']) == 1
            and json.loads(r['tape']) == tape[i].tolist()
            for i, r in enumerate(sorted(ids, key=lambda u: int(u['path'])))), 'History')
    file = src/'observations.csv'
    require(digest(file) == hashes[file.name], 'Archive digest')
    with file.open(encoding='utf-8-sig', newline='') as handle:
        z = panel(csv.DictReader(handle), tape, name != 'R26')
    signature = dict(archive=digest(src/'audit.json'), policy=key, observations=hashes[file.name],
                     tape=hashes['tapes.csv'], fresh=s['passed'])
    return z, signature, s if name == 'O114' else rec['observations']


def covariances(z, first, last):
    """One centered covariance matrix per path. End dates index changes, not levels."""
    require(2 <= first < last < z['q'].shape[1], 'Need two preceding price levels')
    def change(k, shift=0):
        return np.diff(np.log(z[k][:, first-1-shift:last+1-shift]), axis=1)
    q, k = change('q'), change('capacity')
    parts = dict(P=change('spot'), lag=change('spot', 1), Q=q, K=k, R=q-k)
    if 'active' in z:
        a = change('active')
        parts.update(U=a-k, load=q-a)
    x = np.stack(list(parts.values()), axis=1)
    x -= x.mean(axis=2, keepdims=True)
    return list(parts), x @ x.transpose(0, 2, 1) / (last-first)


def metrics(names, gram):
    def cov(a, b):
        return float(gram[names.index(a), names.index(b)])
    sd = dict(zip(names, np.sqrt(gram.diagonal()).tolist(), strict=True))
    require(np.isfinite(gram).all() and min(sd[k] for k in ('Q', 'P', 'lag', 'K', 'R')) > 0,
            'Undefined correlation')
    q = sd['Q']
    v = {k: x/q for k, x in sd.items() if k != 'Q'}
    v.update(Q_sd=q, P_sd=sd['P'], cov=cov('P', 'lag')/q**2,
             autocorr=cov('P', 'lag')/(sd['P']*sd['lag']),
             offset_K=cov('K', 'R')/(sd['K']*sd['R']), beta_K=cov('K', 'Q')/q**2)
    for label, price in [('now_', 'P'), ('lag_', 'lag')]:
        for k in names[2:]:
            v[label+k] = cov(price, k)/(sd[price]*q)
    return v


def identities(v, running):
    require(all(np.isfinite(list(v.values()))), 'Nonfinite score')
    close(v['cov'], v['autocorr']*v['P']*v['lag'], 1e-11)
    close(v['beta_K'], (1+v['K']**2-v['R']**2)/2, 1e-11)
    close(v['beta_K'], v['K']**2+v['offset_K']*v['K']*v['R'], 1e-11)
    close(v['P_sd'], v['P']*v['Q_sd'], 1e-11)
    for s in ('now_', 'lag_'):
        close(v[s+'Q'], v[s+'K']+v[s+'R'], 1e-11)
        if running:
            close(v[s+'R'], v[s+'U']+v[s+'load'], 1e-11)
        else:
            require(s+'U' not in v and s+'load' not in v, 'No active-line series')


def spread(x):
    a, b, c, d, e = np.quantile(x, [0, .1, .5, .9, 1]).tolist()
    return dict(min=a, p10=b, median=c, p90=d, max=e, mean=float(np.mean(x)),
                sd=float(np.std(x, ddof=1)), positive=int(np.count_nonzero(np.asarray(x) > 0)))


def window(z, first, last, target):
    names, grams = covariances(z, first, last)
    pooled = metrics(names, grams.mean(0))
    sample = [metrics(names, g) for g in grams]
    for row in [pooled, *sample]:
        identities(row, 'active' in z)
    stats = {k: spread([row[k] for row in sample]) for k in pooled}
    # Marginal counts are descriptive. A joint crossing is one path meeting every lower bound.
    tests = [k for k in ('now_Q', 'lag_Q', 'P', 'cov') if k in target]
    above = {k: sum(row[k] >= target[k][0] for row in sample) for k in tests}
    joint = sum(all(row[k] >= target[k][0] for k in tests) for row in sample)
    both = sum(row['now_Q'] > 0 and row['lag_Q'] > 0 for row in sample)
    return dict(changes=last-first+1, paths=len(sample), pooled=pooled, dispersion=stats,
                at_least=above, joint_at_least=joint, both_positive=both), sample


def validate(v):
    check_hashes(v, FILES)
    require(v['plan'] == PLAN and v['targets'] == targets() and list(v['cases']) == PLAN['cases'],
            'Complete scope required')
    for name, case in v['cases'].items():
        require(case['source']['fresh'] == 2208 and set(case['windows']) == set(PLAN['windows']),
                'Archive coverage')
        for k, r in case['windows'].items():
            first, last = PLAN['windows'][k]
            require(r['changes'] == last-first+1 and r['paths'] == PLAN['paths']
                    and 0 <= r['both_positive'] <= r['paths']
                    and 0 <= r['joint_at_least'] <= min(r['at_least'].values())
                    and max(r['at_least'].values()) <= r['paths'], 'Path counts')
            identities(r['pooled'], name != 'R26')
            require(set(r['dispersion']) == set(r['pooled']), 'Missing statistics')
            for d in r['dispersion'].values():
                require(d['min'] <= d['p10'] <= d['median'] <= d['p90'] <= d['max']
                        and d['sd'] >= 0 and 0 <= d['positive'] <= r['paths'], 'Dispersion')
    return v


def run(e, out, name=None):
    private_directory(out)
    sig = fingerprints(FILES)
    cases, detail = {}, []
    bounds = targets()
    for case in ([name] if name else SOURCES):
        z, meta, previous = archive(e, case)
        windows = {}
        for k, dates in PLAN['windows'].items():
            summary, by = window(z, *dates, bounds[k])
            windows[k] = summary
            detail.extend(dict(case=case, window=k, path=i, **r) for i, r in enumerate(by))
        # Independent replication of the original national-window ratios and correlations.
        p = windows['national']['pooled']
        close(p['P'], previous['now']['ratio'] if case == 'O114' else previous['price_ratio'], 1e-11)
        for clock in ('now', 'lag'):
            close(p[clock+'_Q'], previous[clock]['total'], 1e-11)
        cases[case] = dict(source=meta, windows=windows)
        print(case, {k: {j: round(r['pooled'][j], 6) for j in KEYS} for k, r in windows.items()})
    # R26 has no choice of active lines. Leave those fields empty in the combined table.
    labels = list(dict.fromkeys(k for row in detail for k in row))
    data = [dict.fromkeys(labels, '') | row for row in detail]
    v = dict(sha256_lf=sig, plan=PLAN, targets=bounds, cases=cases)
    check_hashes(v, FILES)
    if not name:
        validate(v)
    return finish(out, v, {'path_scores.csv': data})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--e', required=True, type=Path)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--name', choices=SOURCES)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    require(not (args.publish and args.name), 'Only publish all three cases')
    result = run(args.e, args.out, args.name)
    if args.publish:
        write_json(OUT, validate(result))
