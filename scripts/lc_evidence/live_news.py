"""#382: pre-window demand installments. No model solution or refit of the late segment."""
import argparse
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from . import live_demand as src
from .record import (ROOT, VERIFY, check_hashes, fingerprints, finish, months, private_directory,
                     read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_live_news_20261225.json'
OUT = VERIFY/DOC.name
FILES = [*src.FILES, src.OUT, DOC, Path(__file__).resolve()]
P = read(DOC)
PREC = P['precision']
RHO = P['rho']
NAMES = P['proxies']
WEIGHTS = P['kernels']
ALIASES = {'late': 'front', 'late_half': 'half'}
FILTERS = dict(level=0., growth=1., filtered=RHO)
QUANTILE = PREC['quantile']


def kernel(name='original'):
    """Shares of the full innovation realized in months 0, 1, 2."""
    w = tuple(WEIGHTS[name])
    require(len(w) == 3 and min(w) >= 0 and sum(w) == 1, 'Schedule')
    return w


def scales(name='original'):
    """Complete-innovation sigma. Nonoriginal entries are pre-only *alternative* moment matches."""
    key = ALIASES.get(name, name)
    if key == 'original':
        initial = src.scales()
        return {k: initial[k] for k in NAMES}
    v = verify(read(OUT))
    return {k: v['results'][k]['schedules'][key]['pre_implied'] for k in NAMES}


def filtered():
    """Pre 1-rho*L residual standard deviations (regression df, calendar controls)."""
    v = read(src.OUT)
    src.verify(v)
    return {k: original(v, k)['residual_sd'] for k in NAMES}


def original(v, key):
    [r] = [z for z in v['comparisons'] if z['name'] == key and z['mode'] == 'calendar' and
           z['start'] == (src.CELL if key == 'battery' else src.PRE)[0]]
    return r


def theory(name, n):
    """Exact stationary unit-innovation autocovariance of x and its two observed filters."""
    w = np.asarray(kernel(name))
    c = np.correlate(w, w, mode='full')[2:]
    v = (c[0]+2*RHO*c[1]+2*RHO**2*c[2])/(1-RHO**2)
    a = RHO*v+c[1]+RHO*c[2]
    g = np.r_[v, a, (RHO*a+c[2])*RHO**np.arange(n-2)]
    out = {}
    for key, f in FILTERS.items():
        ac = (1+f*f)*g[:3]-f*(g[[1, 0, 1]]+g[1:4])
        out[key] = dict(cov=ac.tolist(), acf=(ac[1:]/ac[0]).tolist())
    np.testing.assert_allclose(out['filtered']['cov'], c, rtol=0, atol=1.e-14)
    return out, g[np.abs(np.subtract.outer(np.arange(n), np.arange(n)))]


def calendar(train):
    dates = train+src.REVIEW
    n, m = len(dates), len(train)
    month = np.asarray([int(t[5:]) for t in dates])
    x = np.column_stack((np.ones(n), np.arange(n), month[:, None] == np.arange(2, 13)))
    d = np.eye(n)
    residual = d[1:]-RHO*d[:-1]
    fit = residual[:m-1]@x
    require(np.linalg.matrix_rank(fit) == 13 and n == m+17, 'Calendar design')
    # Estimate level trend/seasonality on filtered pre observations only.
    remove = d-x@np.linalg.lstsq(fit, residual[:m-1], rcond=None)[0]
    op = {}
    for key, f in FILTERS.items():
        z = remove if key == 'level' else remove[1:]-f*remove[:-1]
        cut = len(z)-17
        early, review = z[:cut], z[cut:]
        op[key] = {k: v-v.mean(axis=0) for k, v in [('pre', early), ('review', review)]}
    return op, (remove[1:]-RHO*remove[:-1])[-17:]


def measure(x):
    """Scale uses n; two shapes divide by whole-window energy. Never replace zero energy."""
    n = x.shape[-1]
    ss = np.sum(x*x, axis=-1)
    good = ss > PREC['zero_norm']**2
    values = [np.sqrt(ss/n)]
    for j in [1, 2]:
        num = np.sum(x[..., j:]*x[..., :-j], axis=-1)
        values.append(np.divide(num, ss, where=good, out=np.full_like(ss, np.nan)))
    return np.stack(values, axis=-1)


def finite(op, cov):
    z = op@cov@op.T
    h = [float(np.trace(z, offset=j)) for j in range(3)]
    return dict(n=len(z), trace=h[0], cov=[v/len(z) for v in h], shape=[v/h[0] for v in h[1:]])


def draw(w, n, seed, reps):
    rng = np.random.default_rng(seed)
    size = PREC['batch']
    require(reps % size == 0, 'Simulation batch')
    for _ in range(reps//size):
        signs = 2*rng.integers(0, 2, (size, n+PREC['burn']+2), dtype=np.int8)-1
        yield lfilter(w, [1., -RHO], signs, axis=1)[:, -n:]


def sign_statistics(op, name, n, seed, reps):
    out = {k: {t: [] for t in windows} for k, windows in op.items()}
    for x in draw(kernel(name), n, seed, reps):
        for k, windows in op.items():
            for t, a in windows.items():
                out[k][t].append(measure(x@a.T))
    return {k: {t: np.vstack(samples) for t, samples in windows.items()} for k, windows in out.items()}


def joint(pilot, sims, matrix):
    """Pilot fixes a distance. Include undefined rank draws in the conservative tail count."""
    ok = np.isfinite(pilot).all(axis=1)
    valid = np.isfinite(sims).all(axis=1)
    y = pilot[ok]
    avg = y.mean(0)
    cov = np.cov(y.T, bias=True)
    require(np.linalg.eigvalsh(cov).min() > 1.e-12, 'Nondegenerate pilot')
    inv = np.linalg.inv(cov)
    def score(a):
        return np.sum(((a-avg)@inv)*(a-avg), axis=-1)
    values = np.sort(score(sims[valid]))
    missing = int((~valid).sum())
    reports = {}
    for key, cell in matrix.items():
        require(np.isfinite(cell).all(), 'Observed shape')
        distance = float(score(cell))
        tail = int(len(values)-np.searchsorted(values, distance-PREC['tie'], side='left'))+missing
        p = (1+tail)/(1+len(sims))
        reports[key] = dict(stat=distance, tail=tail, rank=p,
                            mc_sd=float(np.sqrt(p*(1-p)/len(sims))), undefined=missing,
                            pilot_undefined=int((~ok).sum()))
    return reports


def simulation(op, schedule, rows_by_proxy, cov, sd):
    size = len(cov)
    pilot, sample = [sign_statistics(op, schedule, size, PREC['seed_'+suffix], PREC[label])
                     for suffix, label in [('pilot', 'pilot'), ('rank', 'draws')]]
    result = {k: {} for k in rows_by_proxy}
    for key, windows in op.items():
        columns = {name: {} for name in rows_by_proxy}
        for phase, matrix in windows.items():
            z = sample[key][phase]
            finite_draw = np.isfinite(z).all(1)
            bands = np.quantile(z[finite_draw, 1:], QUANTILE, axis=0).T.tolist()
            scale = np.quantile(z[:, 0], QUANTILE)
            expectation = finite(matrix, cov)
            interest = {name: measure(matrix@values) for name, values in rows_by_proxy.items()}
            test = joint(pilot[key][phase][:, 1:], z[:, 1:], {k: r[1:] for k, r in interest.items()})
            for name, obs in interest.items():
                columns[name][phase] = dict(observed=obs.tolist(), unit_expected=expectation,
                                            scale_band=(scale*sd[name]).tolist(), shape_bands=bands, **test[name])
        both = joint(*[np.column_stack([v[key][t][:, 1:] for t in windows]) for v in (pilot, sample)],
                     {k: np.concatenate([cells[t]['observed'][1:] for t in windows])
                      for k, cells in columns.items()})
        for name in columns:
            columns[name]['linked'] = both[name]
            result[name][key] = columns[name]
    return result


def holm(values):
    names = sorted(values, key=values.get)
    z = np.maximum.accumulate([(len(names)-i)*values[k] for i, k in enumerate(names)])
    return {k: float(min(1., x)) for k, x in zip(names, z, strict=True)}


def compute(archive, dest):
    dest = private_directory(dest)
    parent = read(src.OUT)
    src.verify(parent)
    data = rows(archive/'signals.csv', parent['local_sha256']['signals.csv'])
    require([r['month'] for r in data] == src.CAL and tuple(NAMES) == src.MAIN and RHO == src.RHO and
            P['calendar'] == dict(start=src.PRE[0], battery=src.CELL[0], last=src.PRE[-1],
                                  next=src.REVIEW[0], end=src.REVIEW[-1]), 'Inputs')
    sd = scales()
    results, moments, local = {}, {}, []
    for train in (src.PRE, src.CELL):
        dates = train+src.REVIEW
        block = [r for r in data if r['month'] in dates]
        op, follow = calendar(train)
        inputs = {name: np.array([float(r[name]) for r in block])
                  for name in NAMES if (name == 'battery') == (train == src.CELL)}
        for name, y in inputs.items():
            baseline = original(parent, name)
            late = float(np.linalg.norm(follow@y)/np.sqrt(17))
            require(abs(late-baseline['review_rms']) < 1e-11, 'Transition to review')
            pre = op['filtered']['pre']@y
            residual_sd = float(np.linalg.norm(pre)/np.sqrt(len(pre)-13))
            require(abs(residual_sd-baseline['residual_sd']) < 1e-11, 'Pre-window nuisance fit')
            results[name] = dict(fixed=sd[name], filtered_sd=residual_sd, review_unscaled_rms=late,
                                 levels=len(train), schedules={})
        for schedule in WEIGHTS:
            long_run, cov = theory(schedule, len(dates))
            moments[schedule] = long_run
            if schedule in ALIASES:
                require(moments[ALIASES[schedule]] == long_run, 'Delay equivalence')
                continue
            trials = simulation(op, schedule, inputs, cov, sd)
            for name, z in trials.items():
                pre = z['filtered']['pre']
                trace = pre['unit_expected']['trace']
                implied = float(np.sqrt(len(train)-1)*pre['observed'][0]/np.sqrt(trace))
                if schedule == 'original':
                    ref = original(parent, name)
                    np.testing.assert_allclose([implied, trace, *pre['observed'][1:], *pre['unit_expected']['shape']],
                                               [sd[name], ref['kernel_trace'], ref['lag1'], ref['lag2'],
                                                ref['kernel_lag1'], ref['kernel_lag2']], rtol=0, atol=2e-11)
                results[name]['schedules'][schedule] = dict(pre_implied=implied, **z)
                for kind, items in z.items():
                    for phase, r in items.items():
                        local.append(dict(proxy=name, schedule=schedule, transform=kind, segment=phase, **{
                            k: r[k] for k in ['stat', 'tail', 'rank', 'mc_sd', 'undefined', 'pilot_undefined']}))
            print('Calendar, schedule:', len(train), schedule, flush=True)
    adjusted = holm({k: r['schedules']['original']['filtered']['pre']['rank'] for k, r in results.items()})
    v = dict(section=382, design=P, sha256_lf=fingerprints(FILES), parent_reproduced=True,
             stationary=moments, pure_delays=ALIASES, results=results, original_filtered_pre_holm=adjusted,
             model_estimation=False, selection=False, review_used_for_scales=False)
    return verify(finish(dest, v, {'diagnostics.csv': local}))


def verify(cert):
    check_hashes(cert, FILES)
    require(cert['design'] == P and cert['pure_delays'] == ALIASES and
            set(cert['results']) == set(NAMES) and not any(cert[k] for k in
            ['model_estimation', 'selection', 'review_used_for_scales']), 'Scope')
    sd = scales()
    for name, r in cert['results'].items():
        require(r['fixed'] == sd[name] and abs(r['fixed']-r['schedules']['original']['pre_implied']) < 1.e-11,
                'Original #367')
        require(set(r['schedules']) == set(WEIGHTS)-set(ALIASES), 'Unique schedules')
        for trial in r['schedules'].values():
            for kind in FILTERS:
                for phase in ['pre', 'review', 'linked']:
                    cell = trial[kind][phase]
                    require(0 <= cell['undefined'] <= cell['tail'] <= PREC['draws'] and
                            cell['rank'] == (1+cell['tail'])/(1+PREC['draws']), 'Finite rank')
    return cert


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', nargs=2, type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if not args.local:
        require(not args.publish, 'Local inputs')
        artifact = verify(read(OUT))
    else:
        with np.errstate(all='raise', under='ignore'):
            artifact = compute(*args.local)
        if args.publish:
            write_json(OUT, artifact)
        elif OUT.exists():
            require(read(OUT) == artifact, 'Independent process')
    print('Original filtered pre Holm ranks:', artifact['original_filtered_pre_holm'])
