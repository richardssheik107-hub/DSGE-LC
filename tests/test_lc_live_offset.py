"""Independent full-path checks of #391 and #394 without grouping any histories."""
import argparse
from collections import defaultdict
from pathlib import Path
import unittest

import numpy as np
from scipy.special import softmax
from scripts.lc_evidence import live_offset as m, live_scale, live_timing, live_tree_verify
from scripts.lc_evidence.record import digest, mapped, read, require, rows


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1.e-9, atol=2.e-10)


def history(root, trial, config):
    profile, mode, term = (trial[k] for k in ('profile', 'mode', 'term'))
    if profile == 'original':
        model = live_scale.model(live_scale.CASES[6], config).core
        path = (root/'库存底线A/c006'/term/'d5/direct' if mode == 'free' else
                root/'限仓树A/c006/near'/term/'d5')
    else:
        i = {'half': 3, 'front': 1}[profile]
        model = live_timing.model(i, config).core
        path = root/'时序树A'/f's{i:02}'/mode/term/'d5'
    require(digest(path/'solution.npz') == trial['solution'], 'Frozen solution')
    ids = np.arange(4096)
    with np.load(path/'solution.npz', allow_pickle=False) as archive:
        layer = np.stack([archive['x'+str(j)][ids//(8**(4-j)), :2] for j in range(5)], axis=1)
        # Directly recover the realized increments from saved state pairs.
        realizations = layer[:, 1:]-layer[:, :-1]*[.8, .75]
        z = [live_tree_verify.controls(model, archive['x'+str(j)], archive['v'+str(j)]) for j in (3, 4)]
        change = [np.log(z[1][k])-np.log(z[0][k][ids//8]) for k in ('spot', 'q', 'physical')]
        y = np.column_stack([*change, np.log(z[1]['forward'])-np.log(z[1]['spot']),
                             (abs(z[1]['inv']) <= 1.e-8).astype(float)])
    require(int(y[:, 4].sum()) == trial['zeros'], 'All inventory states')
    return realizations, y


def data(root, version):
    labels = m.rp.data.WINDOW
    table = rows(root/('代入'+version)/'panel.csv', read(m.rp.data.OUT)['local_sha256']['panel.csv'])
    require([r['month'] for r in table] == labels, 'Monthly alignment')
    def series(k):
        return np.asarray([float(r[k]) for r in table])
    values = {k: series(k) for k in m.rp.data.FIELDS}
    sd = m.rp.news.filtered()
    sd['composite'] = read(m.rp.tree.sc.cost.OUT)['settings']['composite']['sigma']
    levels = mapped(rows(root/('需求'+version)/'months.csv',
                         read(m.rp.news.src.OUT)['local_sha256']['months.csv']), 'month')
    for k, start, num, den in [('qty_622', '2020-01', 'lfp', 'n622'), ('qty_523', '2020-01', 'lfp', 'n523'),
                               ('qty_battery', '2022-04', 'lfpgwh', 'ncmgwh')]:
        stamps = [t for t in sorted(levels) if t >= start]
        y = np.array([np.log(float(levels[t][num]))-np.log(float(levels[t][den])) for t in stamps])
        calendar = np.array([int(t[-2:]) for t in stamps])
        controls = np.c_[np.ones(len(y)), np.arange(len(y)), calendar[:, None] == np.arange(2, 13)]
        x = controls[1:]-.8*controls[:-1]
        u = y[1:]-.8*y[:-1]
        coeff = np.linalg.lstsq(x[:-17], u[:-17], rcond=None)[0]
        err = u-x@coeff
        sd[k] = np.std(err[:-17], ddof=13)
        values[k] = err[-17:]
    actual = {}
    for j in range(1, 17):
        a, b = table[j-1], table[j]
        def change(k):
            return np.log(float(b[k])/float(a[k]))
        actual[j] = [change('spot')-change('cpi'), change('q'), change('U'),
                     np.log(float(b['close1'])/float(b['spot'])), change('I')]
    return sd, values, actual


def weight(series, sd, paths, j, d, c, clock, proxy, role):
    error = np.zeros(len(paths))
    for col, name, n, age, part in [(0, proxy, 2, d, 'demand'), (1, 'composite', 4, c, 'cost')]:
        if role not in ('both', part):
            continue
        for offset in range(n):
            if clock == 'mask' and offset < age:
                continue
            end = j-offset-(age if clock == 'shift' else 0)
            require(0 <= end < 17, 'Signal date')
            error += ((series[name][end]-paths[:, 3-offset, col])/sd[name])**2
    return softmax(-.5*error)


def verify_replica(target, saved, series, sd, paths, y, actual):
    for role in ('prior', 'demand', 'cost', 'both'):
        source = [r for r in saved if all(r[k] == target[k] for k in ('profile', 'mode', 'term')) and
                  r['role'] == role]
        require(len(source) == 14, 'All original months')
        fit = []
        for j, r in enumerate(source, 3):
            w = weight(series, sd, paths, j, 0, 0, 'shift', 'material_622', role)
            pred = w@y
            close(np.r_[pred, 1./(w@w)], [float(r[k]) for k in [*m.rp.KEYS, 'share', 'neff']])
            fit.append(pred[:4])
        truth = np.array([actual[j][:4] for j in range(3, 17)])
        errors = np.asarray(fit)-truth
        delta = (((truth-y[:, :4].mean(0))**2-errors**2).mean(0)/(truth**2).mean(0))
        close(delta, target['central'][role]['delta'])
        close(np.sqrt((errors**2).mean(0)), target['central'][role]['rmse'])


def check_score(ref, fit, neff, truth, repeated, prior):
    targets = ['price', 'output', 'smelter', 'basis', 'factory']
    error = truth-fit
    raw = (truth-prior)**2-error**2
    gains = raw.mean(0)/(truth**2).mean(0)
    bias = ((truth.mean(0)-prior)**2-error.mean(0)**2)/(truth**2).mean(0)
    pers = (((truth-repeated)**2-error**2).mean(0)/(truth**2).mean(0))
    def vals(label):
        return [float(ref[k+'_'+label]) for k in targets]
    close([gains, gains-bias, pers], [vals(k) for k in ('gain', 'center', 'persist')])
    close(float(ref['minimum']), min(neff))
    for name, x in [('observed', truth), ('implied', fit), ('residual', error)]:
        if all(ref[k+'_'+name] for k in targets):
            corr = [np.corrcoef(u[1:], u[:-1])[0, 1] for u in x.T]
            close(corr, vals(name))
    for k, mask in [('early', slice(None, len(fit)//2)), ('late', slice(len(fit)//2, None))]:
        close(raw[mask].mean(0)/(truth[mask]**2).mean(0), vals(k))
    omitted = [(np.delete(raw, j, axis=0).sum(0)/(np.delete(truth, j, axis=0)**2).sum(0))
               for j in range(len(fit))]
    close([np.min(omitted, axis=0), np.max(omitted, axis=0)], [vals('drop_low'), vals('drop_high')])


def local(study, version, folder):
    cert = m.verify(read(folder/'audit.json'))
    require(cert == read(m.OUT), 'Valid output')
    old = read(m.rp.OUT)
    root = study/'实据校核_20261225'
    config = live_scale.settings(study/'真实校准_20261225')
    sd, source, actual = data(root, version)
    original = rows(root/('实绩代入'+version)/'paths.csv', old['local_sha256']['paths.csv'])
    scores, details = {}, defaultdict(list)
    def key(r):
        return int(r['ix']), r['window'], r['clock'], r['proxy'], int(r['dlag']), int(r['clag'])
    for name, sha in cert['local_sha256'].items():
        for r in rows(folder/name, sha):
            group = key(r)
            require(r['window'] == name.split('_')[0] and int(r['future']) == int(min(group[4:]) < 0),
                    'No leakage')
            if 'scores' in name:
                scores[group] = r
            else:
                details[group].append(r)
    total = 0
    for ix, target in enumerate(old['trials']):
        x, y = history(root, target, config)
        verify_replica(target, original, source, sd, x, y, actual)
        for tag, ref in scores.items():
            if tag[0] != ix:
                continue
            _, window, clock, proxy, d, c = tag
            z = details[tag]
            end = range(5, 17 if window == 'common' else 15)
            require([r['end'] for r in z] == [m.rp.data.WINDOW[j] for j in end], 'Comparable endpoints')
            w = np.array([weight(source, sd, x, j, d, c, clock, proxy, 'both') for j in end])
            values, neff = w@y, 1./np.einsum('ij,ij->i', w, w)
            recorded = [[float(a[k]) for k in ('price', 'output', 'smelter', 'basis', 'share', 'neff')]
                        for a in z]
            close(np.c_[values, neff], recorded)
            truth = np.array([actual[j] for j in end])
            repeated = np.array([actual[j-1] for j in end])
            sel = [0, 1, 2, 3, 2]
            check_score(ref, values[:, sel], neff, truth, repeated, y.mean(0)[sel])
            total += len(z)
        print('Verified comparisons and original roles', total, (ix+1)*14*4, flush=True)
    require(total == 39144 and len(scores) == len(details) == 3612, 'Complete audit')
    for tag, item in cert['counts'].items():
        window, mode, proxy, d, c = tag.split('/')
        group = [scores[j, window, mode, proxy, int(d), int(c)] for j in range(12)]
        for k, label in [('gain', 'improved'), ('center', 'centered'), ('drop_low', 'robust')]:
            close([sum(float(r[name+'_'+k]) > 1.e-12 for r in group) for name in m.KEYS], item[label])


class OffsetChecks(unittest.TestCase):
    def test_information(self):
        u = np.arange(17, dtype=float)
        p = np.array([[1., 2., 3., 4.]])
        end = np.array([5])
        for age, expected in enumerate((2., 0., 2.)):
            close(m.distance(u, p, 1., end, 2, age, 'shift'), [[expected]])
        for age, expected in enumerate((2., 1., 0.)):
            close(m.distance(u, p, 1., end, 2, age, 'mask'), [[expected]])
        with self.assertRaises(ValueError):
            m.distance(u, p, 1., np.array([3]), 4, 2, 'shift')
        with self.assertRaises(ValueError):
            m.distance(u, p, 1., end, 4, -1, 'mask')

    def test_marginalization(self):
        rng = np.random.default_rng(394)
        x = np.repeat(rng.normal(size=(256, 4, 2)), 16, axis=0)
        out = rng.normal(size=(4096, 4))
        zero = rng.random(4096) > .5
        paths, table = m.compact(x, out, zero)
        compressed = (paths**2).sum((1, 2))[None, :]
        fit, mass, n = m.prediction(compressed, compressed*0, table)
        w = softmax(-.5*(x*x).sum((1, 2)))
        close(fit[0], w@out)
        close([mass[0], n[0]], [w@zero, 1./(w@w)])

    def test_level_and_dispersion(self):
        observed = np.arange(1., 21.).reshape(4, 5)
        y = m.metrics(observed, observed, np.zeros(5), observed)
        self.assertAlmostEqual(y['price_gain'], 1.)
        self.assertAlmostEqual(y['price_gain'], y['price_bias']+y['price_center'])
        self.assertIsNone(y['price_residual'])

    def test_public(self):
        r = m.verify(read(m.OUT))
        self.assertEqual(r['score_rows'], 3612)
        self.assertEqual(r['histories'], 39144)
        self.assertEqual(len(r['counts']), 301)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', type=Path, nargs=2, required=True)
    parser.add_argument('--version', choices=['A', 'B'], required=True)
    args = parser.parse_args()
    local(args.local[0], args.version, args.local[1])
