"""#370. Score both independently solved partitions without refitting shocks or deleting failures."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import live_scale as sc
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, write_json)


OUT = VERIFY / sc.DOC.name
FILES = list(dict.fromkeys([*sc.FILES, Path(__file__).resolve(),
                            sc.ROOT/'tests/test_lc_live_scale.py']))
ST = sc.stats
E = ST.screen
SET = sc.P['independent']
N = SET['n']
PRIMARY = (0, 'primary', 'composite', 'material_622')
REP = sc.CASES.index(PRIMARY)
MAP = {0: 'common', 9: 'slots', 21: 'arrivals', 33: 'both'}
WINDOW = [17, 22, 26]
COLS = ST.KEYS + ST.NEW
PROBS = [.05, .5, .95]
SCOPE = list(ST.SCOPE)


def tape():
    require(SET['burn'] == E.B == 20 and N == ST.N == 2048 and SET['months'] == 26, 'Path design')
    return np.random.default_rng(SET['seed']).choice([-1., 1.], size=(N, E.B+26, 8))


def record(folder, parts, i, version):
    """Version and hash checks as in live_scale.load, computing the common fingerprint once."""
    path = folder/str(i % parts)/f'p{i:03d}.json'
    r = read(path)
    require(r.pop('sha256_lf') == version and r['id'] == i and r['settings'] == list(sc.CASES[i]),
            'Changed source or case ' + str(i))
    binary = path.with_suffix('.npz')
    if not r['ok']:
        require(not binary.exists(), 'Orphan policy')
        return r, None
    require(digest(binary) == r['artifact'], 'Changed coefficients ' + str(i))
    with np.load(binary, allow_pickle=False) as z:
        model = {k: z[k] for k in z.files}
    require(set(model) == {'G', 'T', 'M', 'W', 'h', 'signs'} and
            all(np.isfinite(a).all() for a in model.values()), 'Coefficient set')
    return r, model


def paired(a, b, i, version):
    left, z = record(a, 5, i, version)
    right, z2 = record(b, 4, i, version)
    require(left == right and ((z is None and z2 is None) or
            all(np.array_equal(z[k], z2[k]) for k in z)), 'Independent runs disagree at ' + str(i))
    return left, z


def gate(rec):
    require(rec['ok'], 'No solution')
    domain = rec['domain']
    raw = sc.P['gate']['raw']
    require(domain['children'] == rec['branches'] and domain['exceptions'] == len(rec['exceptions']),
            'Branch accounting')
    passed = (domain['exceptions'] == 0 and domain['nonpositive'] == 0 and domain['minimum'] > 0
              and max(domain['budget'], domain['raw']) <= raw)
    require(passed == domain['meets'], 'Conditional gate mismatch')
    flags = (rec['steady'] < 1.e-10 and max(rec['linear'], rec['original']) < 1.e-8 and
             rec['portfolio_error'] < 1.e-7 and rec['neutral'] == 3 and rec['margin'] > 0 and
             max(rec['support'], rec['covariance']) < 1.e-10)
    if rec['settings'][1] != 'none':
        flags = bool(flags and rec['direction'] < 1.e-7 and rec['mapping'] < 1.e-6 and
                     rec['minimum'] > 0 and rec['center'] < 1.e-10)
    return bool(flags)


def matrix_check(z, rec, config):
    i, kind, c, d = rec['settings']
    prices, signals, _ = config
    require(rec['case'][0] == MAP[i] and rec['volatility'] == [signals[d], prices[c], .01, .01],
            'Same shock design')
    require(len(z['M']) == (23 if kind != 'none' else 18), 'Shadow quote already appended once')
    np.testing.assert_allclose(z['M'][-1], z['M'][6]@z['T'], atol=1.e-11, rtol=0)
    np.testing.assert_allclose(z['h'], rec['holdings'], atol=1.e-12, rtol=0)
    np.testing.assert_allclose(z['W'][:2, :2]*.01, np.diag([.25*signals[d], prices[c]]),
                               atol=1.e-12, rtol=0)
    require(rec['branches'] == len(z['signs']) == 2**z['W'].shape[1], 'Full sign support')


def distance(real, model, use):
    """Relative Frobenius discrepancy, with the data (not the model) setting units."""
    block = np.ix_(use, use)
    weight = np.sqrt(np.outer(real.diagonal()[use], real.diagonal()[use]))
    require(np.min(weight) > 0, 'Degenerate market series')
    measure = real[block]/weight
    return float(np.linalg.norm((model[block]-real[block])/weight)/np.linalg.norm(measure))


def moments(z, target, j, down):
    """Raw signed coefficients, independent unit signs. Never rescale or optimize the columns."""
    design = sc.cone.design(z, j, down)
    model = np.einsum('itk,jtk->ij', design, design)
    ix = [0, 1, 2, 4, 5]
    if not down:
        full = np.zeros_like(target)
        full[np.ix_(ix, ix)] = model
        model = full
    groups = dict(market=[0, 1, 4, 5], shared=ix)
    if down:
        groups.update(core=list(range(6)), volume=[1, 2, 3], stock_spread=[2, 3, 4, 5])
    return {name: distance(target, model, use) for name, use in groups.items()}


def quantiles(metrics, names, market):
    require(metrics.shape == (N, len(names)) and np.isfinite(metrics).all(), 'All sign histories')
    triple = np.quantile(metrics, PROBS, axis=0).T
    levels = np.asarray([market[k] for k in names])
    in_band = (levels >= triple[:, 0]) & (levels <= triple[:, 2])
    return triple, in_band


def dated_paths(paths, j, down, h):
    x = paths[:, :h]
    if h != 17:
        return E.stats(x, stock=j), E.COLS
    return ST.metrics(x[:, :, 5], x[:, :, 4], x[:, :, 6]-x[:, :, 5], x[:, :, -1]-x[:, :, 6],
                      x[:, :, 7+j], x[:, :, 17] if down else None), COLS if down else ST.KEYS


def assess(z, rec, draws, actual, target, distributions, distances):
    paths = E.simulate(z, rec['index'], draws)
    down = rec['settings'][1] != 'none'
    require(paths.shape == (N, 26, len(z['M'])) and np.isfinite(paths).all(), 'Unfiltered tapes')
    result = {}
    for j, view in enumerate(SCOPE):
        norm = moments(z, target, j, down)
        distances.extend(dict(id=rec['id'], view=view, subset=key, gap=x) for key, x in norm.items())
        entry = dict(gaps=norm)
        for h in WINDOW:
            values, labels = dated_paths(paths, j, down, h)
            triple, hit = quantiles(values, labels, actual[str(h)])
            for name, row, ok in zip(labels, triple, hit, strict=True):
                distributions.append(dict(id=rec['id'], scope=view, window=h, metric=name,
                                          p05=row[0], p50=row[1], p95=row[2], covered=int(ok)))
            # Keep all metrics locally. The main view has every triple in the public record.
            if view == 'main':
                entry[str(h)] = dict(q=triple.round(10).tolist(),
                                     outside=[k for k, ok in zip(labels, hit) if not ok])
            if h == 17:
                u = (values[:, 6] < 0) & (values[:, 7] > 0)
                entry.update(upstream=int(u.sum()), u_b=float(triple[6, 1]), u_s=float(triple[7, 1]))
                if down:
                    d = (values[:, 10] > 0) & (values[:, 11] < 0)
                    shares = (values[:, 13] < 0) & (values[:, 14] > 0)
                    entry.update(downstream=int(d.sum()), pair=int((shares & d).sum()),
                                 six=int((u & d & shares).sum()))
        result[view] = entry
    return result


def scan(study, run, a, b, out):
    dest = private_directory(out)
    require(len(sc.CASES) == 160 and REP == 16 and sc.cone.B == E.B and sc.cone.H == 17, 'Preset')
    version = fingerprints(sc.FILES)
    cfg = sc.settings(run)
    draws = tape()
    actual17, rest = ST.obs(study, run)
    actual = {'17': actual17, **rest}
    observed = sc.cone.survey(ST.split.load(study)[10], 'spot', 'close')
    rows_out, distances, all_stats, cases = [], [], [], []
    for i, case in enumerate(sc.CASES):
        rec, z = paired(a, b, i, version)
        if not rec['ok']:
            cases.append(dict(id=i, choice=list(case), ok=False, exception=rec['exception'], detail=rec['detail']))
            print('Retained failure:', i, rec['exception'], flush=True)
            continue
        matrix_check(z, rec, cfg)
        valid = gate(rec)
        domain = rec['domain']
        rows_out.append(dict(id=i, **domain, linear_pass=valid, portfolio_success=rec['portfolio_success'],
                             linear=rec['linear'], support=rec['support'], portfolio_error=rec['portfolio_error'],
                             variance=rec['variance'], margin=rec['margin'], artifact=rec['artifact']))
        measured = assess(z, rec, draws, actual, observed, all_stats, distances)
        cases.append(dict(id=i, choice=list(case), ok=True, linear_pass=valid, artifact=rec['artifact'],
                          portfolio_success=rec['portfolio_success'], linear=rec['linear'],
                          portfolio_error=rec['portfolio_error'], domain=domain,
                          exceptions=rec['exceptions'], **measured))
        if i % 10 == 9 or i == REP:
            print('Checked', i, 'domain', domain['meets'], flush=True)
    present = [r for r in cases if r['ok']]
    diag = [r['domain'] for r in present]
    totals = {k: sum(r[k] for r in diag) for k in ('children', 'nonpositive', 'exceptions', 'meets')}
    totals.update(solved=len(present), failures=len(cases)-len(present),
                  solver_success=sum(r['portfolio_success'] for r in present),
                  linear=sum(r['linear_pass'] for r in present),
                  largest=dict(Counter(str(r['row']) for r in diag)))
    report = dict(section=370, design=sc.P, sha256_lf=fingerprints(FILES), quantiles=PROBS,
                  cases=cases, paired=len(cases), totals=totals, selected=REP, observed=actual,
                  columns={'17': COLS, '22': list(E.COLS), '26': list(E.COLS)},
                  reweighted=False, nonlinear_solution=False, estimated=False)
    require(fingerprints(sc.FILES) == version, 'Source changed during read')
    return finish(dest, report, {'domains.csv': rows_out, 'gaps.csv': distances, 'metrics.csv': all_stats})


def verify(report):
    check_hashes(report, FILES)
    require(report['design'] == sc.P and report['selected'] == REP and not any(report[k] for k in
            ('reweighted', 'nonlinear_solution', 'estimated')), 'Unchanged scope')
    require(report['paired'] == len(report['cases']) == len(sc.CASES) == 160 and
            [r['choice'] for r in report['cases']] == [list(c) for c in sc.CASES], 'All results')
    for i, rec in enumerate(report['cases']):
        require(rec['id'] == i, 'Order')
        if not rec['ok']:
            require(rec['exception'], 'Failure missing')
            continue
        info = rec['domain']
        expected = {0: 16, 9: 64, 21: 64, 33: 256}[rec['choice'][0]]
        require(info['children'] == expected and len(rec['exceptions']) == info['exceptions'] and
                0 <= info['nonpositive'] <= expected-info['exceptions'], 'Missing children')
        for view in SCOPE:
            x = rec[view]
            require(0 <= x['upstream'] <= N and (rec['choice'][1] == 'none' or
                    0 <= x['six'] <= x['pair'] <= x['downstream'] <= N), 'Sign frequencies')
            require(all(v >= 0 and np.isfinite(v) for v in x['gaps'].values()), 'Covariance distances')
        for h in WINDOW:
            row = rec['main'][str(h)]
            count = len(ST.KEYS) if h == 17 and rec['choice'][1] == 'none' else len(report['columns'][str(h)])
            require(len(row['q']) == count and all(len(q) == 3 and sorted(q) == q and np.isfinite(q).all()
                    for q in row['q']), 'Quantile bands')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['study', 'run', 'a', 'b', 'out']:
        parser.add_argument('--'+key, type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if not any(vars(args).values()):
        print('Portable record:', verify(read(OUT))['totals'])
        return
    require(args.study and args.run and args.a and args.b and args.out, 'Private paths required')
    v = verify(scan(args.study, args.run, args.a, args.b, args.out))
    if args.publish:
        write_json(OUT, v)
    elif OUT.exists():
        require(read(OUT) == v, 'Independent process changed results')
    print(v['totals'])


if __name__ == '__main__':
    main()
