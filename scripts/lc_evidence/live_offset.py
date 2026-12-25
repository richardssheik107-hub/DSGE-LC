"""#394. Distinguish delayed propagation from missing recent releases on fixed #391 histories."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from . import live_replay as rp
from .record import (ROOT, VERIFY, check_hashes, finish, fingerprints, months, private_directory,
                     read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_live_offset_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
FILES = list(dict.fromkeys([*rp.FILES, rp.OUT, DOC, Path(__file__).resolve()]))
DAYS = {'common': np.arange(5, 17), 'leakage': np.arange(5, 15)}
KEYS = ['price', 'output', 'smelter', 'basis', 'factory']
COLUMNS = [0, 1, 2, 3, 2]
EPS = 1.e-12
MODES = [('shift', 'common'), ('mask', 'common'), ('shift', 'leakage')]


def series(study, version):
    data = rp.data
    src = data.source(study, version == 'B')
    panel = data.combine(src[0], data.residuals(*src[1:]))
    dates = [v['month'] for v in panel]
    for k, (a, b) in P['windows'].items():
        require([dates[j] for j in DAYS[k]] == months(a, b), 'Common outcomes')
    def col(key):
        return np.asarray([row[key] for row in panel])
    actual = np.column_stack([np.diff(np.log(col('spot')/col('cpi'))), np.diff(np.log(col('q'))),
                              np.diff(np.log(col('U'))), np.log(col('close1')/col('spot'))[1:],
                              np.diff(np.log(col('I')))])
    np.testing.assert_allclose(actual[2:, :4], rp.observed(panel, 'spot', 'close'), rtol=0., atol=1.e-12)
    sd = rp.news.filtered()
    sd['composite'] = read(rp.tree.sc.cost.OUT)['settings']['composite']['sigma']
    signals = {name: col(name) for name in sd}
    book = rows(study/'实据校核_20261225'/('需求'+version)/'months.csv',
                read(rp.news.src.OUT)['local_sha256']['months.csv'])
    for name, base, num, den in [('qty_622', 'material_622', 'lfp', 'n622'),
                                 ('qty_523', 'material_523', 'lfp', 'n523'),
                                 ('qty_battery', 'battery', 'lfpgwh', 'ncmgwh')]:
        pre = data.training(base)
        selected = [r for r in book if r['month'] >= pre[0]]
        require([r['month'] for r in selected] == pre+dates, 'Quantity proxy history')
        values = np.log([float(r[num])/float(r[den]) for r in selected])
        errors, _ = data.filter_signal(values, pre+dates, len(pre), .8, True)
        train = errors[:len(pre)-1]
        sd[name] = float(np.linalg.norm(train)/np.sqrt(len(train)-13))
        signals[name] = errors[len(train):]
    require(set(signals) == set(P['proxies']) | {'composite'} and min(sd.values()) > 0., 'Proxy scales')
    return dates, actual, signals, sd


def compact(projected, decisions, zero):
    # Integrate out all construction histories with equal weights, including each zero indicator.
    paths, pos, count = np.unique(projected.reshape(rp.N, 8), axis=0, return_inverse=True, return_counts=True)
    require(len(paths) == 256 and min(count) == max(count) == 16, 'Equal conditional mass')
    values = np.zeros((len(paths), 5))
    np.add.at(values, pos.ravel(), np.column_stack([decisions, zero]))
    return paths.reshape(-1, 4, 2), values/16


def distance(signal, projected, scale, end, length, age, clock):
    slots = np.arange(4-length, 4)
    if clock == 'mask':
        require(age >= 0, 'Cannot unmask the future')
        slots = slots[slots < 4-age]
        idx = end[:, None]+slots-3
    else:
        require(clock == 'shift', 'Offset convention')
        idx = end[:, None]+slots-3-age
    require(np.all((idx >= 0) & (idx < len(signal))), 'No wraparound')
    return ((signal[idx][:, None, :]-projected[:, slots][None, :, :])**2).sum(2)/scale**2


def prediction(d, c, table):
    exponent = -.5*(d+c)
    w = np.exp(exponent-exponent.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    require(w.min() > 0. and np.isfinite(w).all(), 'All histories retained')
    fitted = w@table
    return fitted[:, :4], fitted[:, 4], 16./np.sum(w*w, axis=1)


def metrics(actual, fit, prior, prev):
    """Normalized gains relative to an unconditional tree and previous actual change."""
    y = actual
    base, err = y-prior, y-fit
    total = (y*y).sum(0)
    gap = base*base-err*err
    delta = gap.sum(0)/total
    centered = ((base-base.mean(0))**2-(err-err.mean(0))**2).sum(0)/total
    bias = len(y)*(base.mean(0)**2-err.mean(0)**2)/total
    require(np.max(abs(delta-centered-bias)) < 1.e-10, 'Bias and dispersion identity')
    before = len(y)//2
    remove = (gap.sum(0)-gap)/(total-y*y)
    def acf(v):
        a, b = v[:-1]-v[:-1].mean(0), v[1:]-v[1:].mean(0)
        den = np.linalg.norm(a, axis=0)*np.linalg.norm(b, axis=0)
        return [float(n/d) if d > 0. and s > EPS else None
                for n, d, s in zip((a*b).sum(0), den, np.minimum(np.ptp(a, axis=0), np.ptp(b, axis=0)), strict=True)]
    rel = ((y-prev)**2-err**2).sum(0)/total
    collect = dict(gain=delta, center=centered, bias=bias, persist=rel, rmse=np.sqrt((err**2).mean(0)),
                   early=gap[:before].sum(0)/(y[:before]**2).sum(0),
                   late=gap[before:].sum(0)/(y[before:]**2).sum(0),
                   drop_low=remove.min(0), drop_high=remove.max(0), hits=(gap > EPS*total).sum(0),
                   sign=(y*fit > 0).sum(0), observed=acf(y), implied=acf(fit), residual=acf(err))
    return {k+'_'+name: None if values[i] is None else float(values[i])
            for name, values in collect.items() for i, k in enumerate(KEYS)}


def replica(ix, r, stamped, paths, table, signals, sd, actual, stored):
    require(r['solution'] == stamped['solution'] and r['policy'] == stamped['policy'] and
            r['zeros'] == stamped['zeros'], 'Exact finite tree')
    end = np.arange(3, 17)
    d, c = [distance(signals[k], paths[:, :, j], sd[k], end, h, 0, 'shift')
            for j, (k, h) in enumerate([('material_622', 2), ('composite', 4)])]
    peak = 0.
    for role, target in stamped['central'].items():
        fit, mass, neff = prediction(d*int(role in ('both', 'demand')), c*int(role in ('both', 'cost')), table)
        select = [s for s in stored if s['role'] == role and
                  all(stamped[k] == s[k] for k in ('profile', 'mode', 'term'))]
        require([s['end'] for s in select] == months('2024-08', '2025-09'), '#391 dates')
        earlier = np.asarray([[float(s[k]) for k in [*rp.KEYS, 'share', 'neff']] for s in select])
        diff = abs(np.column_stack((fit, mass, neff))-earlier)
        np.testing.assert_allclose(earlier, np.column_stack((fit, mass, neff)), atol=1.e-9, rtol=1.e-11)
        y = actual[2:, :4]
        gain = (((y-table[:, :4].mean(0))**2-(y-fit)**2).sum(0)/(y**2).sum(0))
        np.testing.assert_allclose(gain, target['delta'], atol=1.e-12, rtol=0.)
        peak = max(peak, float(diff[:, :4].max()))
    return dict(ix=ix, error=peak)


def aggregate(scores):
    group = defaultdict(list)
    for r in scores:
        group[r['window'], r['clock'], r['proxy'], r['dlag'], r['clag']].append(r)
    def pack(a):
        def hits(item, stat='gain'):
            return sum(all(r[k+'_'+stat] > EPS for k in item) for r in a)
        return dict(n=len(a), improved=[hits([k]) for k in KEYS], centered=[hits([k], 'center') for k in KEYS],
                    persistent=[hits([k], 'persist') for k in KEYS],
                    all_primary=hits(KEYS[:4]), price_qty_stock=hits(KEYS[:3]),
                    price_stock=hits([KEYS[0], KEYS[2]]), price_alt=hits([KEYS[0], KEYS[4]]),
                    both_halves=[sum(min(r[k+'_early'], r[k+'_late']) > EPS for r in a) for k in KEYS],
                    robust=[hits([k], 'drop_low') for k in KEYS])
    def ranges(a):
        def span(values):
            items = [v for v in values if v is not None]
            return [] if not items else [float(min(items)), float(np.median(items)), float(max(items))]
        return {k+'_'+s: span([r[k+'_'+s] for r in a]) for k in KEYS
                for s in ['gain', 'bias', 'center', 'observed', 'implied', 'residual', 'persist']}
    brief, main = {}, {}
    for key, block in group.items():
        label = '/'.join(map(str, key))
        brief[label] = pack(block)
        if key[2] == 'material_622' and key[0] == 'common':
            main[label] = ranges(block)
    return brief, main


def run(study, version, dest):
    folder = private_directory(dest)
    cert = rp.validate(read(rp.OUT))
    stored = rows(study/'实据校核_20261225'/('实绩代入'+version)/'paths.csv', cert['local_sha256']['paths.csv'])
    dates, actual, signals, sd = series(study, version)
    scores, by_month, checks = [], [], []
    for ix, (trial, existing) in enumerate(zip(rp.TRIALS, cert['trials'], strict=True)):
        sample, r = rp.evidence(study, version, trial)
        require(r['passed'] and existing['passed'], 'All twelve trees')
        decisions, zero, projected = sample
        paths, table = compact(projected, decisions, zero)
        prior = decisions.mean(0)[COLUMNS]
        checks.append(replica(ix, r, existing, paths, table, signals, sd, actual, stored))
        for clock, label in MODES:
            end = DAYS[label]
            grid = P['shift'] if label == 'common' else P['placebo']
            costs = {lag: distance(signals['composite'], paths[:, :, 1], sd['composite'], end, 4, lag, clock)
                     for lag in grid}
            for proxy, dlag in product(P['proxies'], grid):
                d = distance(signals[proxy], paths[:, :, 0], sd[proxy], end, 2, dlag, clock)
                for clag, c in costs.items():
                    meta = dict(ix=ix, window=label, clock=clock, proxy=proxy, dlag=dlag, clag=clag,
                                future=int(min(dlag, clag) < 0))
                    fit, mass, neff = prediction(d, c, table)
                    v = metrics(actual[end-1], fit[:, COLUMNS], prior, actual[end-2])
                    scores.append(dict(**meta, **v, minimum=neff.min(), weighted_zero=mass.mean()))
                    by_month.extend(dict(**meta, end=dates[t], price=fit[j, 0], output=fit[j, 1],
                                         smelter=fit[j, 2], basis=fit[j, 3], share=mass[j], neff=neff[j])
                                    for j, t in enumerate(end))
        print('Timing comparisons', ix+1, len(scores), flush=True)
    counts, main = aggregate(scores)
    report = dict(plan=P, sha256_lf=fingerprints(FILES), score_rows=len(scores), histories=len(by_month),
                  replicas=checks, keys=KEYS, counts=counts, primary=main, estimated=False)
    tables = {}
    for label in DAYS:
        for name, all_rows in [('scores', scores), ('paths', by_month)]:
            tables[f'{label}_{name}.csv'] = [d for d in all_rows if d['window'] == label]
    return verify(finish(folder, report, tables))


def verify(v):
    check_hashes(v, FILES)
    require(v['plan'] == P and v['keys'] == KEYS and not v['estimated'] and len(v['replicas']) == 12 and
            max(x['error'] for x in v['replicas']) < 1.e-10, 'Input versions and exact replica')
    require(len(v['counts']) == 43*7 and len(v['primary']) == 18 and
            v['score_rows'] == 43*7*12 and v['histories'] == (18*12+25*10)*7*12, 'All timing scenarios')
    for tag, block in v['counts'].items():
        window, mode, proxy, d, c = tag.split('/')
        require(block['n'] == 12 and all(0 <= t <= 12 for t in block['improved']) and
                (window == 'leakage' or min(int(d), int(c)) >= 0), 'Clock separation')
        if d == c == '0' and window == 'common':
            require(block == v['counts'][f'common/shift/{proxy}/0/0'], 'Zero lag')
        if d == '2' and mode == 'mask':
            require(block == v['counts'][f'common/mask/material_622/2/{c}'], 'Unobserved demand')
    return v


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', nargs=2, type=Path)
    parser.add_argument('--version', choices=['A', 'B'])
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if not args.local:
        require(not args.publish, 'Authorized local data required')
        value = verify(read(OUT))
    else:
        require(args.version in ('A', 'B'), 'Data version')
        value = run(args.local[0], args.version, args.local[1])
        if args.publish:
            write_json(OUT, value)
        elif OUT.exists():
            require(value == read(OUT), 'Replication')
    print('Comparisons and months', value['score_rows'], value['histories'])
