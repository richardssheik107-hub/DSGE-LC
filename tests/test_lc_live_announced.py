"""Independent #396 check, from archived bulletin vintages, trading days and tree states."""
import argparse
from datetime import date
from itertools import product
from pathlib import Path
import unittest

import numpy as np
from scipy.special import softmax, logsumexp

from scripts.lc_evidence import live_announced as a, live_curve_data as data, live_scale
from scripts.lc_evidence.record import (ROOT, VERIFY, check_hashes, digest, mapped, months,
                                        read, require, rows)
from tests import test_lc_live_offset as audit

METRICS = ['joint', 'other', 'improvement', 'external', 'spot_err', 'q_err', 'i_err', 'basis_err',
           'q_gain', 'q_hits']
TARGET = months('2024-08', '2026-06')
FLAGGED = {'2024-11', '2025-02', '2025-04', '2025-05', '2025-08', '2026-02', '2026-04', '2026-06'}


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=1.e-10, atol=1.e-10)


def issues(study, version):
    history = study/'生产决策_20261220/Mysteel'
    sha = read(ROOT/'references/lc_evidence_cross_outlook_20261220.json')['private_sha256']
    archive = mapped(rows(history/'archive.csv', sha['archive.csv']), 'code')
    earlier = mapped(rows(history/'monthly.csv', sha['monthly.csv']), 'month')
    require(all(digest(history/r['source_local']) == r['sha256'] for r in archive.values()),
            'Warm source fingerprints')
    root = study/'改期与市场_20261225/排产延续A'
    other = read(VERIFY/'lc_evidence_forecast_extension_20261225.json')['local_sha256']
    stamp = rows(root/'核验/vintages.csv', other['vintages.csv'])
    files = {digest(p) for p in root.glob('*.html')} | {r['sha256'] for r in archive.values()}
    require(len(stamp) == 26 and all(r['sha256'] in files for r in stamp), 'Extension sources')
    vintages = mapped([d for d in stamp if d['selected'] == 'True'], 'month')
    for t, v in vintages.items():
        require(v['reported'] == min(z['reported'] for z in stamp if z['month'] == t), 'Earliest release')
    reported = mapped(rows(study/'实据校核_20261225'/('排产'+version)/'issues.csv',
                           read(a.plan.OUT)['local_sha256']['issues.csv']), 'target')
    result = []
    for t in ['2024-07', *TARGET]:
        if t <= '2025-07':
            prior = archive[earlier[t]['plan_code']]
            actual = archive[earlier[t]['actual_code']]
        else:
            prior = vintages[data.src.shift(t, -1)]
            actual = vintages[t]
        r = reported[t]
        require(prior['plan_month'] == actual['month'] == t and
                r['forecast'] == prior['reported'] < actual['reported'] == r['release'] and
                bool(r['flags']) == (t in FLAGGED), 'Bulletin vintage, calendar and notices')
        require(r['plan_source'] == prior['source_url'] and r['report_source'] == actual['source_url'],
                'Bulletin URLs')
        close([float(r[k]) for k in ('planned', 'prior', 'reported')],
              [float(prior['planned_t']), float(prior['actual_t']), float(actual['actual_t'])])
        if result:
            require(result[-1]['release'] == r['forecast'], 'Contiguous issues')
            close(float(result[-1]['reported']), float(prior['actual_t']))
        result.append(r)
    return result


def timing(study, version):
    records = issues(study, version)
    run = study/'真实校准_20261225'
    date_list, _, daily, _ = data.src.market(run)
    market = mapped(rows(run/'市场B/monthly.csv', read(data.wind.PRIMARY)['local_sha256']['monthly.csv']), 'month')
    wind = mapped(rows(run/'216时点C/same_date.csv', read(data.wind.OUT)['local_sha256']['same_date.csv']), 'day')
    times = [v['target'] for v in records]
    dates = [[day for day in date_list if day[:7] == t][9] for t in times]
    require(all(market[t]['day'] == d for t, d in zip(times, dates, strict=True)), 'Market clock')
    early = [i for i, r in enumerate(records[1:]) if r['forecast'][:10] < dates[i+1]]
    require([t for i, t in enumerate(TARGET) if i not in early] == ['2025-04'] and
            records[9]['forecast'][:10] == dates[9], 'Same-day exclusion')
    samples = dict(full=list(range(23)), early=early, initial=[i for i in early if TARGET[i] <= '2025-09'],
                   extension=[i for i in early if TARGET[i] >= '2025-10'],
                   clean=[i for i in early if TARGET[i] not in FLAGGED])
    published = sum(records[i+1]['forecast'][:7] < TARGET[i] for i in early)
    periods = [date.fromisoformat(t+'-01') for t in times+['2026-07']]
    length = np.array([(u-t).days for t, u in zip(periods, periods[1:])])
    planned = np.array([float(r['planned']) for r in records])
    base = np.array([float(r['reported']) for r in records[:-1]])
    signals = dict(total=np.log(planned[1:]/base), changes=np.log(planned[1:]/planned[:-1]),
                   daily=np.log((planned[1:]/length[1:])/(base/length[:-1])))
    def series(k):
        return np.array([float(market[t][k]) for t in times])
    def growth(x):
        return np.log(x[1:]/x[:-1])
    outcomes = {}
    for name, key in [('close', 'c'), ('settle', 's')]:
        future = np.array([float(daily[data.name(t, 1)][d][key]) for t, d in zip(times, dates, strict=True)])
        for spot, p in [('spot', series('spot')), ('wind', np.array([float(wind[d]['wind']) for d in dates]))]:
            for scheme in signals:
                q = series('q')/(length if scheme == 'daily' else 1.)
                outcomes[spot, name, scheme] = np.column_stack([
                    growth(p/series('cpi')), growth(q), growth(series('mysteel')), np.log(future[1:]/p[1:])])
    narrow = rows(study/'实据校核_20261225'/('代入'+version)/'panel.csv',
                  read(a.replay.data.OUT)['local_sha256']['panel.csv'])
    require([r['month'] for r in narrow[2:]] == times[:15], 'SMM on common window')
    trimmed = {}
    for spot, quote in product(('spot', 'wind'), ('close', 'settle')):
        y = outcomes[spot, quote, 'total'][:14].copy()
        y[:, 2] = growth(np.array([float(r['U']) for r in narrow[2:]]))
        trimmed[spot, quote] = y
    return signals, samples, published, outcomes, trimmed


def kernel(y, r, width, mode):
    if mode == 'parent':
        # Average the gross quantity ratios over child histories, not their logs.
        possible = logsumexp(y[:, 1].reshape(-1, 8), axis=1)-np.log(8.)
    else:
        possible = y[:, 1]
    log = -.5*((possible[None, :]-r[:, None])/width)**2
    out = softmax(log, axis=1)
    if mode == 'parent':
        out = np.repeat(out/8, 8, axis=1)
    require(np.all(out > 0), 'No branch dropping')
    return out


def rescore(truth, fitted, prior):
    norm = np.linalg.norm(truth, axis=0)
    z = (truth-fitted)/norm
    p = (truth-prior)/norm
    def pair(t):
        return np.array([np.linalg.norm(t)*.5, np.linalg.norm(np.delete(t, 1, axis=1))/np.sqrt(3)])
    return np.r_[pair(z), pair(p)-pair(z), np.linalg.norm(z, axis=0),
                 np.linalg.norm(p[:, 1])-np.linalg.norm(z[:, 1]), ((fitted[:, 1]*truth[:, 1]) > 0).sum()]


def fields(row):
    return np.asarray([float(row[k]) for k in METRICS])


def check_tree(ix, parent, reported, archive, data0, signals, masks, market, old, saved):
    xs, history = archive
    sd, source, actual = data0
    audit.verify_replica(parent, saved['former'], source, sd, xs, history, actual)
    y = history[:, :4]
    scores, mix, dated = saved['full'], saved['overlap'], saved['dates']
    post = {role: np.stack([audit.weight(source, sd, xs, j, 0, 0, 'shift', 'material_622', role)
                            for j in range(3, 17)]) for role in ('prior', 'demand', 'cost', 'both')}
    cert = {(r['mode'], r['sample']): fields(r) for r in reported['primary']}
    before = {(r['mode'], r['role']): fields(r) for r in reported['initial']}
    kept = []
    for mapping, mode, width in product(signals, ('parent', 'concurrent'), (.025, .05, .1)):
        mass = kernel(y, signals[mapping], width, mode)
        fit = mass@y
        if mode == 'parent':
            p = mass.reshape(-1, 512, 8)
            close(fit, p.sum(2)@y.reshape(512, 8, 4).mean(1))
        key = ix, mapping, mode, width
        for (spot, quote, scheme), x in market.items():
            if mapping != scheme:
                continue
            for label, idx in masks.items():
                expected = rescore(x[idx], fit[idx], y.mean(0))
                close(expected, fields(scores[key+(spot, quote, label)]))
                if (spot, quote) == ('spot', 'close'):
                    if label == 'early':
                        kept.append([expected[8] > 0., expected[3] > 0.])
                    if mapping == 'total' and width == .05:
                        close(expected, cert[mode, label])
        if mapping != 'total' or width != .05:
            continue
        for j, t in enumerate(TARGET):
            r = dated[key+(t,)]
            close([int(r['eligible']), *[float(r[k]) for k in ('return', 'growth', 'upstream', 'basis')]],
                  [int(j in masks['early']), *fit[j]])
        for role, w in post.items():
            # Independent log weights using every realized state increment from the tree.
            now = softmax(np.log(mass[:14])+np.log(w), axis=1)
            prior, updated = w@y, now@y
            take = masks['initial']
            for (spot, quote), truth in old.items():
                expected = rescore(truth[take], updated[take], prior[take])
                close(expected, fields(mix[key+(role, spot, quote)]))
                if (spot, quote) == ('spot', 'close'):
                    close(expected, before[mode, role])
    close([reported[k] for k in ('q_improved', 'external_improved', 'both')],
          [*np.sum(kept, axis=0), np.all(kept, axis=1).sum()])


def local(study, version):
    root = study/'实据校核_20261225'
    dest = root/('排产实绩核'+version)
    cert = read(dest/'audit.json')
    check_hashes(cert, a.FILES)
    require(cert == read(a.OUT), 'Public record and A/B')
    signals, masks, published, market, old = timing(study, version)
    require({k: len(u) for k, u in masks.items()} == cert['counts'] and cert['prior_month'] == published,
            'Date and source masks')
    idx = masks['early']
    actual = market['spot', 'close', 'total'][idx, 1]
    plan = signals['total'][idx]
    scale = actual@actual
    close([cert['plan_only'][k] for k in ('sign', 'ratio', 'loss')],
          [(actual*plan > 0.).sum(), np.sqrt((plan@plan)/scale), np.sqrt(np.sum((plan-actual)**2)/scale)])
    previous = read(a.replay.OUT)
    archive = dict(former=rows(root/('实绩代入'+version)/'paths.csv',
                               previous['local_sha256']['paths.csv']))
    for label, cols, count in [('full', ['spot', 'quote', 'sample'], 4320),
                               ('overlap', ['role', 'spot', 'quote'], 384), ('dates', ['month'], 552)]:
        name = label+'.csv'
        data1 = rows(dest/name, cert['local_sha256'][name])
        archive[label] = {(int(r['tree']), r['mapping'], r['mode'], float(r['width']),
                           *[r[k] for k in cols]): r for r in data1}
        require(len(data1) == len(archive[label]) == count, 'No selective rows')
    raw = audit.data(root, version)
    config = live_scale.settings(study/'真实校准_20261225')
    for j, (s, t) in enumerate(zip(previous['trials'], cert['cases'], strict=True)):
        require(s['solution'] == t['solution'] and j == t['tree'], 'Tree identity')
        check_tree(j, s, t, audit.history(root, s, config), raw, signals, masks, market, old, archive)
        print('Checked', version, j+1, (j+1)*360, (j+1)*32, flush=True)


class AnnouncedChecks(unittest.TestCase):
    def test_joint_excluding_output(self):
        rng = np.random.default_rng(396)
        x, fit, prior = rng.normal(size=(3, 22, 4))
        expected = rescore(x, fit, prior)
        close(fields(a.summary(x, fit, prior)), expected)
        fit[:, 1] += 100.
        altered = a.summary(x, fit, prior)
        close([altered['other'], altered['external']], expected[[1, 3]])
        self.assertGreater(altered['joint'], expected[0])

    def test_no_child_revelation(self):
        rng = np.random.default_rng(0)
        tree = rng.normal(size=(4096, 4))*.025
        tree[:8, 1] = np.linspace(-.4, .4, 8)
        obs = np.array([-.03, .1])
        for mode in ('parent', 'concurrent'):
            expected = kernel(tree, obs, .05, mode)
            close(a.weights(obs, a.signal(tree, mode), .05), expected)
        self.assertGreater(a.signal(tree, 'parent')[0], tree[:8, 1].mean())
        self.assertEqual(np.ptp(a.signal(tree, 'parent')[:8]), 0.)

    def test_public(self):
        cert = read(a.OUT)
        check_hashes(cert, a.FILES)
        self.assertEqual(len(cert['cases']), 12)
        self.assertEqual((cert['full'], cert['overlap'], cert['prior_month']), (4320, 384, 3))
        self.assertEqual(cert['counts'], dict(full=23, early=22, initial=13, extension=9, clean=15))
        self.assertEqual([s['solution'] for s in cert['cases']],
                         [s['solution'] for s in read(a.replay.OUT)['trials']])
        for r in cert['cases']:
            for t in r['primary']+r['initial']:
                p, q, u, b = fields(t)[4:8]
                close([p*p+q*q+u*u+b*b, p*p+u*u+b*b], [4*t['joint']**2, 3*t['other']**2])


if __name__ == '__main__':
    cmd = argparse.ArgumentParser()
    cmd.add_argument('--study', type=Path, required=True)
    cmd.add_argument('--version', choices=['A', 'B'], required=True)
    opts = cmd.parse_args()
    local(opts.study, opts.version)
