"""#312. Independently reconstruct pair contributions from saved states and marginal values.

python -B -X utf8 -W error -m tests.test_lc_sc_synchrony --local DAY OUT
"""
from calendar import monthrange
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import sc_synchrony as s
from scripts.lc_evidence.record import digest, months, read, require, rows

LABELS = ['separate', 'line', 'ore', 'both']
ROUTES = ['sc', 'mica', 'salt']
GROUPS = dict(other=[1, 2], mica=[1], salt=[2])
STARTS = list(range(20, 197, 22))


def near(a, b, tol=1.e-10):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


class Identities(unittest.TestCase):
    def test_secant(self):
        own = np.array([[2., 1., 3., 3., 3., 4.]])
        toll = np.array([[1., .5, .5, 2., 2.+1.e-12, 4.]])
        w = s.secant(toll, own)
        share = toll/(own+toll)
        self.assertTrue(np.all(w >= np.minimum(share[:, 1:], share[:, :-1])-1.e-13))
        self.assertTrue(np.all(w <= np.maximum(share[:, 1:], share[:, :-1])+1.e-13))
        self.assertAlmostEqual(w[0, 0], 1/3)
        near(w*np.diff(np.log(toll/own)), np.diff(np.log((own+toll)/own)), 1.e-14)
        # Equal levels still admit a non-zero offset between two components.
        y = np.array([[1., 1., 2.]])
        pieces = np.array([[[.2, -.2], [-.5, 1.5]]])
        near(s.transform(y, pieces), np.array([[[.2, -.2], [-.5*np.log(2.), 1.5*np.log(2.)]]]))
        with self.assertRaises(ValueError):
            s.secant(toll, -own)

    def test_contributions(self):
        a = np.array([[.5, .8, -.2], [3., 4., 2.]])
        b = np.array([[1., 1.6, -.4], [6., 8., 4.]])
        d = s.stats(a, b, a)
        for k in ('corr', 'relative', 'amplitude'):
            self.assertAlmostEqual(d[k], 1.)
        e = s.stats(a, -a, a)
        self.assertAlmostEqual(e['amplitude'], 0.)
        self.assertAlmostEqual(e['opposite'], 1.)
        u = np.stack([2*a, -a], axis=2)
        v = np.stack([2*b, -b], axis=2)
        c = s.contributions(u, v, a, b)
        near(c['corr'], [2, -1])
        near(c['spread_variance'], [2, -1])
        with self.assertRaises(ValueError):
            s.contributions(u, v, b, a)

    def test_sampling(self):
        x = np.arange(240)[None, :]
        d = dict(q=x, direct=x[:, :-1])
        for a, b in zip(s.sample(d, True)['q'], s.sample(d, True)['direct'], strict=True):
            near(a[:-1], b)
        self.assertEqual(s.sample(d, True)['q'][:, 0].tolist(), STARTS)
        self.assertEqual(s.sample(d, False)['q'][0].tolist(), list(range(20, 240)))


class Publication(unittest.TestCase):
    def test_report(self):
        j = s.validate(read(s.OUT))
        self.assertEqual(list(j['cases']), LABELS)
        self.assertEqual(s.PLAN['starts'], STARTS)
        self.assertEqual(s.PLAN['groups'], GROUPS)
        self.assertEqual(j['constants']['installed'], [.4, .35, .25])
        self.assertEqual(j['constants']['toll'], [.6, .2, .2])
        self.assertEqual(j['constants']['exposure'], [1., 1., 1.])
        self.assertEqual(j['constants']['shocks'], ['z_omega', 'z_m', 'z_pj', 'z_kappa'])
        self.assertEqual(len({d['archive'] for d in j['inputs'].values()}), 4)
        for item in j['history'].values():
            row = item['main']
            near(row['imperfect']**2, (1-row['amplitude'])*row['relative']**2)
        for name, item in j['cases'].items():
            self.assertAlmostEqual(item['lines'][0]/item['lines'][1], 1+(name in ('line', 'both')))
            self.assertAlmostEqual(item['rush'][0]/item['rush'][1], 1+(name in ('ore', 'both')))
            for period in ('windows', 'post'):
                table = item[period]
                self.assertTrue(all(0 < x <= 1. for x in table['loading']))
                for record in table['groups'].values():
                    for v in ('gross', 'own', 'hours', 'rate'):
                        a = record[v]
                        self.assertTrue(-1 <= a['corr'] <= 1 and 0 <= a['opposite'] <= 1)
                        self.assertTrue(0 <= a['amplitude'] <= 1 and a['relative'] > 0)
                        self.assertAlmostEqual(a['imperfect']**2, (1-a['amplitude'])*a['relative']**2)
                    near(record['direct']['corr'][-1], record['rearranged']['corr'][-1])
                    near(record['direct']['spread_variance'][-1], record['rearranged']['spread_variance'][-1])
        invalid = deepcopy(j)
        invalid['cases']['ore']['windows']['groups']['mica']['direct']['corr'][0] += .01
        with self.assertRaises(ValueError):
            s.validate(invalid)


def diffs(x):
    return x[:, 1:]-x[:, :-1]


def pair(x):
    return (x[:, 1:]+x[:, :-1])/2


def logstep(x):
    return np.log(x[:, 1:]/x[:, :-1])


def moments(a, b):
    x = a-a.mean(axis=1, keepdims=True)
    y = b-b.mean(axis=1, keepdims=True)
    return x.reshape(-1)@y.reshape(-1)


def independent(m, z, take, report):
    """Salt gives the common price. Reconstruct receipts without reading saved pressure."""
    x = take(z['state'])
    K = (x[:, :, 6]+.45*x[:, :, 9]+.8*x[:, :, 10])[:, :, None]
    T = m.tau*((1-m.e)*x[:, :, 19]+m.e/m.loss*((1-m.late)*take(z['c'])+m.late*x[:, :, 5]))

    def fields(k, n=3):
        return np.stack([take(z[k+'_'+r]) for r in ROUTES[:n]], -1)
    q = fields('q')
    toll = T[:, :, None]*np.array([.6, .2, .2])
    near(toll, fields('toll'), 1.e-13)
    own = q-toll
    activity = fields('a')
    weights = np.array([.4, .35, .25])
    f = weights-m.ded*np.array([.6, .2, .2])
    rate = own/(activity*f)
    near(rate, fields('rate'), 1.e-13)
    k = np.array([getattr(m, 'ore', 1.)*m.c0.spot, m.c0.spot, 0.])
    pressure = fields('arrivals', 2)
    pressure = np.concatenate([pressure-1, np.zeros_like(K)], axis=2)*k
    near(pressure[:, :, :2], fields('pressure', 2), 1.e-13)
    common = m.curve*(rate[:, :, 2:]-m.r0)
    near(pressure+m.slopes*(rate-m.r0)-common, 0., 1.e-13)
    u = activity/K
    h = (u@weights)[:, :, None]
    total = logstep(q.sum(2))
    dT = diffs(toll)
    price = pair(activity)*f/m.slopes*diffs(common)
    active = pair(rate)*f
    equipment = active*pair(u)*diffs(K)
    load = active*pair(K)*diffs(h)
    gap = active*diffs(activity)-equipment-load
    ore = -pair(activity)*f/m.slopes*diffs(pressure)
    L = m.slopes/(m.slopes+k*pair(activity)/m.c0.q)
    near(report['loading'], np.median(L, axis=(0, 1)))
    c = m.slopes+k*pair(activity)/m.c0.q
    near(report['rate_coefficient_ratio'], np.median(c[:, :, 1]/c[:, :, 0]))
    # Input stock changes are reconstructed within dates, with no differencing across gaps.
    flow = fields('reserve', 2)-x[:, :, 25:27]
    near(flow, fields('arrivals', 2)-own[:, :, :2]/(m.c0.q*f[:2]))
    flow = np.concatenate([flow, np.zeros_like(K)], 2)
    stock = -(1-L)*m.c0.q*f*diffs(flow)
    direct = [equipment, load, gap, price, ore, dT]
    rearranged = [equipment*L, load*L, gap*L, price*L, stock, dT]
    near(sum(direct), diffs(q), 1.e-13)
    near(sum(rearranged), diffs(q), 1.e-13)

    def component(ids):
        def pool(y):
            return y[:, :, ids].sum(axis=2)
        gross, self_run, hours, batch = map(pool, [q, own, activity*f, toll])
        ratio = 2*np.arctanh(diffs(gross)/(2*pair(gross)))
        factor = np.divide(ratio, diffs(gross), out=1./pair(gross), where=diffs(gross) != 0)
        fraction = logstep(gross/self_run)
        gap = logstep(batch/self_run)
        share = batch/gross
        w = np.divide(fraction, gap, out=pair(share), where=abs(gap) > 1.e-7)
        return dict(gross=logstep(gross), own=logstep(self_run), hours=logstep(hours),
                    rate=logstep(self_run/hours), share=share, w=w,
                    direct=[pool(v)*factor for v in direct],
                    rearranged=[pool(v)*factor for v in rearranged])
    A = component([0])
    for key, ids in GROUPS.items():
        B = component(ids)
        target = report['groups'][key]
        near(target['toll_median'], [np.median(d['share']) for d in (A, B)])
        for item in ('gross', 'own', 'hours', 'rate'):
            a, b = A[item], B[item]
            va, vb, ab = moments(a, a), moments(b, b), moments(a, b)
            var = va+vb-2*ab
            values = [ab/np.sqrt(va*vb), (a*b < 0).mean(), np.sqrt(var/moments(total, total)),
                      (np.sqrt(va)-np.sqrt(vb))**2/var, np.sqrt(2*(np.sqrt(va*vb)-ab)/moments(total, total))]
            near([target[item][k] for k in ('corr', 'opposite', 'relative', 'amplitude', 'imperfect')], values)
        for group in ('direct', 'rearranged', 'own_split'):
            key_out = 'own' if group == 'own_split' else 'gross'
            a, b = A[key_out], B[key_out]
            vol = np.sqrt(moments(a, a)*moments(b, b))
            diff = moments(a-b, a-b)
            def parts(panel):
                return [panel['hours'], panel['rate']] if group == 'own_split' else panel[group]
            for i, (x1, y1) in enumerate(zip(parts(A), parts(B), strict=True)):
                near(target[group]['corr'][i], .5*(moments(x1, b)+moments(y1, a))/vol)
                near(target[group]['spread_variance'][i], moments(x1-y1, a-b)/diff)
        u = (1.-.5*(A['w']+B['w']))*(A['own']-B['own'])
        v = (A['w']-B['w'])*(logstep(T)-.5*(A['own']+B['own']))
        spread = A['gross']-B['gross']
        near(u+v, spread)
        near(target['toll_spread'], [moments(c, spread)/moments(spread, spread) for c in (u, v)])
        if len(total) == 288:
            yield key, A['gross'], B['gross'], total


def difference(a, b, y):
    ratio = (a-b).std()/y.std()
    height = abs(a.std()-b.std())/y.std()
    return dict(relative=ratio, corr=np.corrcoef(a, b)[0, 1], opposite=(a*b < 0).mean(),
                amplitude=(height/ratio)**2, imperfect=np.sqrt(ratio**2-height**2))


def check_history(base, history):
    """Re-read the last nine months from the original report via #192, including four overlaps."""
    dates = months('2024-05', '2026-02')
    levels = {r['month']: [float(r[k+'_t']) for k in ROUTES]
              for r in s.t.rs.os.costs.panel(base) if dates[0] <= r['month'] <= '2025-09'}
    for row in s.t.rs.sf.survey(base)[2]:
        new = [row[k] for k in ROUTES]
        require(levels.get(row['month'], new) == new, 'Overlap of reports')
        levels[row['month']] = new
    q = np.array([levels[d] for d in dates])
    days = np.array([monthrange(*map(int, m.split('-')))[1] for m in dates])
    for name, ids in GROUPS.items():
        for unit, scale in [('monthly', np.ones(22)), ('daily', days)]:
            block = history[name+'_'+unit]
            values = []
            for omit in [None, *dates]:
                good = np.array([m != omit for m in dates])
                keep = good[1:] & good[:-1]
                x, o, y = [v/scale for v in (q[:, 0], q[:, ids].sum(1), q.sum(1))]
                values.append(difference(*(np.log(r[1:]/r[:-1])[keep] for r in (x, o, y))))
            for k, v in values[0].items():
                a = [r[k] for r in values]
                near([v, min(a), max(a)], [block['main'][k], *block['bounds'][k]])


def local(day, folder):
    j = s.validate(read(s.OUT))
    check_history(day.parent, j['history'])
    require(read(folder/'audit.json') == j, 'Published record')
    saved = rows(folder/'windows.csv', j['local_sha256']['windows.csv'])
    lookup = {(r['label'], r['comparison'], int(r['path']), int(r['start'])): r for r in saved}
    require(len(saved) == len(lookup) == 4*3*288, 'Windows')
    first = None
    for label in LABELS:
        group = 'expanded' if label == 'separate' else 'supply'
        h, z, m = s.t.frozen(None, day/'整程A', day/'重解A', group, label, 'long')
        record = j['cases'][label]
        meta = j['inputs'][label]
        prefix = day/'市场窗口A'/group/label
        require(digest(prefix/'windows.npz') == meta['source'] and
                all(meta[k] == h[k] for k in meta if k != 'source'), 'Validated archive')
        if first is None:
            first = z['sign'].copy()
        np.testing.assert_array_equal(first, z['sign'])
        flags = (z['peak'] > 1.e-8) | (z['floor'] <= 0) | (z['settlement'] > 1.e-12)
        require(flags.sum() == record['all_failures'], 'Raw flags')
        for period in ('windows', 'post'):
            def take(a):
                if period == 'post':
                    return a[:, 20:]
                return np.vstack([a[:, k:k+22] for k in STARTS])
            block = record[period]
            fail = take(flags)
            require(fail.sum() == block['failures'] and fail.any(1).sum() == block['bad_blocks'], 'Retain flags')
            for key, a, b, y in independent(m, z, take, block):
                stats = []
                for i in range(len(a)):
                    path, window = i % 32, STARTS[i//32]
                    r = lookup[label, key, path, window]
                    require(int(r['failed']) == int(fail[i].any()), 'Window flag')
                    values = difference(a[i], b[i], y[i])
                    near([float(r[k]) for k in values], list(values.values()))
                    stats.append(values)
                for k, limits in record['bounds'][key].items():
                    data = [u[k] for u in stats]
                    near(limits, [min(data), max(data)])
        print(label, record['all_failures'], 'flagged states. All 288 windows plus 32 post-warmup paths checked.')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
