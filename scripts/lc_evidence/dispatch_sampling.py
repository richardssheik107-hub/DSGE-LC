"""Finite-window diagnostics for fixed local dispatch policies. No fitted shocks or parameters."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_moments as dm
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     require, write_json)


OUT = VERIFY / 'lc_evidence_dispatch_sampling_20261222.json'
FILES = [*dm.FILES, Path(__file__).resolve()]
PLAN = dict(names=dm.PLAN['names'], dates=dm.PLAN['dates'], quotes=dm.PLAN['quotes'],
            months=69, rows=27, innovation='4 independent Rademacher signs at every date',
            seeds=[2026122201, 2026122202, 2026122203, 2026122204],
            generator='PCG64', windows_per_seed=32768, batch=2048,
            metrics=['pq', 'sd_p_over_q', 'p_lag_p', 'lag_p_q'],
            quantiles=[.025, .5, .975], cutoff='at or above each observed value separately',
            scope='iid histories from the anchor. Fixed tangent. Same draws for all cases and clocks.')
N = len(PLAN['seeds']) * PLAN['windows_per_seed']


def covariance(x):
    """One centered sample covariance per window, ordered current P, Q, lagged P."""
    require(x.ndim == 3 and x.shape[1] > 1 and x.shape[2] == 3, 'Panel')
    y = x - x.mean(1, keepdims=True)
    return y.swapaxes(1, 2) @ y / (x.shape[1] - 1)


def statistics(c):
    v = np.diagonal(c, axis1=-2, axis2=-1)
    require(np.isfinite(c).all() and np.min(v) > 0., 'Undefined statistic')
    p, q, lag = np.sqrt(v).T
    return np.column_stack([c[:, 0, 1] / (p * q), p / q,
                            c[:, 0, 2] / (p * lag), c[:, 2, 1] / (lag * q)])


def projection(h):
    # dm.loads verifies that the collateral shock has zero response on this
    # slack branch. Draw it at every date nonetheless, with an explicit zero column.
    require(h.shape == (PLAN['rows'], PLAN['months'], 3, 3)
            and np.array_equal(h[1:, :, 2], h[:-1, :, 0]), 'Timing')
    g = np.pad(h, ((0, 0), (0, 0), (0, 0), (0, 1)))
    return np.ascontiguousarray(g.transpose(1, 3, 0, 2).reshape(4 * PLAN['months'], -1))


def simulate(matrix, seed, count, batch):
    require(count > 0 and batch > 0 and count % batch == 0, 'Batch')
    rng = np.random.Generator(np.random.PCG64(seed))
    output = []
    for _ in range(count // batch):
        eps = 2 * rng.integers(0, 2, size=(batch, PLAN['months'], 4), dtype=np.int8) - 1
        panel = eps.reshape(batch, -1).astype(float) @ matrix
        output.append(covariance(panel.reshape(batch, PLAN['rows'], 3)))
    return np.concatenate(output)


def summarize(series, observed):
    return dict(mean=float(series.mean()), minimum=float(series.min()), maximum=float(series.max()),
                positive=int(np.count_nonzero(series > 0)),
                quantiles=np.quantile(series, PLAN['quantiles']).tolist(),
                ge=[int(np.count_nonzero(series >= threshold)) for threshold in observed])


def check_moments(c, h):
    # The expectation of the sample covariance is a sum over separate date-shock
    # directions. It is not the average of the sample correlation coefficients.
    g = h - h.mean(0)
    direct = np.einsum('tdik,tdjk->ij', g, g) / (h.shape[0] - 1)
    se = c.std(axis=0, ddof=1) / np.sqrt(len(c))
    require(se.min() > 0, 'Constant simulated covariance')
    discrepancy = np.max(np.abs(c.mean(0) - direct) / se)
    return statistics(direct[None])[0].tolist(), float(discrepancy)


def validate(v):
    check_hashes(v, FILES)
    require(v['plan'] == PLAN and list(v['cases']) == PLAN['names'] and v['n'] == N
            and len(v['observed']) == 2 and len(set(PLAN['seeds'])) == len(PLAN['seeds']), 'Plan')
    for target in v['observed']:
        require(len(target) == 4 and target[1] > 0.
                and all(abs(target[j]) <= 1. for j in [0, 2, 3]), 'Observed statistics')
    for case in v['cases'].values():
        require(0 <= case['max_covariance_mcse'] < 7 and len(case['at_expected_covariance']) == 4
                and list(case['windows']) == PLAN['metrics'], 'Covariance replication')
        for j, m in enumerate(PLAN['metrics']):
            a = case['windows'][m]
            lo, hi = a['minimum'], a['maximum']
            values = [lo, *a['quantiles'], hi]
            require(len(values) == 5 and np.isfinite(values).all() and values == sorted(values)
                    and lo <= a['mean'] <= hi and len(a['ge']) == 2, 'Sampling range')
            require(0 <= a['positive'] <= N
                    and (a['positive'] == N) == (lo > 0.), 'Sign count')
            require(lo > 0. if j == 1 else -1. <= lo <= hi <= 1., 'Statistic domain')
            for count, observed in zip(a['ge'], v['observed']):
                require(isinstance(count, int) and 0 <= count <= N
                        and (count == 0) == (observed[j] > hi)
                        and (count == N) == (observed[j] <= lo)
                        and (observed[j] <= 0. or a['positive'] >= count), 'Tail')
    return v


def run(base, e, out):
    private_directory(out)
    require(dm.PLAN['paths'] == PLAN['months'], 'Horizon')
    data = dm.observed(base, e)
    targets = np.stack([data, dm.last_quote(base, data)])
    require(targets.shape == (2, PLAN['rows'], 3)
            and np.allclose(targets[:, 1:, 2], targets[:, :-1, 0]), 'Observed timing')
    observed = statistics(covariance(targets))
    result = dict(plan=PLAN, n=N, sha256_lf=fingerprints(FILES), observed=observed.tolist(), cases={})
    detail = []
    for name in PLAN['names']:
        h, quality = dm.loads(name)
        require(quality['neutral'] == 3 and quality['radius'] < 1.00002 and quality['slack'] > 0
                and max(quality['linear'], quality['steady']) < 1e-8 and quality['hedge'] < 1e-7,
                'Tangent solution')
        matrix = projection(h)
        blocks = []
        for seed in PLAN['seeds']:
            c = simulate(matrix, seed, PLAN['windows_per_seed'], PLAN['batch'])
            blocks.append(c)
            for m, series, target in zip(PLAN['metrics'], statistics(c).T, observed.T):
                a = summarize(series, target)
                detail.append(dict(case=name, seed=seed, metric=m, mean=a['mean'],
                                   positive=a['positive'],
                                   low=a['quantiles'][0], median=a['quantiles'][1],
                                   high=a['quantiles'][2], ge_average=a['ge'][0], ge_last=a['ge'][1]))
        all_cov = np.concatenate(blocks)
        expected, z = check_moments(all_cov, h)
        windows = {m: summarize(series, target)
                   for m, series, target in zip(PLAN['metrics'], statistics(all_cov).T, observed.T)}
        for j, m in enumerate(PLAN['metrics']):
            group = [r for r in detail if r['case'] == name and r['metric'] == m]
            close(windows[m]['mean'], np.mean([r['mean'] for r in group]), 1e-11)
            require(windows[m]['positive'] == sum(r['positive'] for r in group), 'Sign tally')
            require(windows[m]['ge'] == [sum(r[key] for r in group)
                                         for key in ['ge_average', 'ge_last']], 'Block counts')
        result['cases'][name] = dict(at_expected_covariance=expected, max_covariance_mcse=z,
                                     windows=windows)
        print(name, [a['ge'] for a in windows.values()], flush=True)
    return finish(out, validate(result), {'seeds.csv': detail})


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for key in ['base', 'e', 'out']:
        cli.add_argument('--' + key, type=Path, required=True)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    audit = run(args.base, args.e, args.out)
    if args.publish:
        write_json(OUT, audit)
