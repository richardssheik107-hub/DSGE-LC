"""Direct scalar least-squares and date checks for the realized LC price gap."""
import gzip
import json
from pathlib import Path
import sys
import unittest
import numpy as np

from scripts.lc_evidence import realized_gap as rg
from scripts.lc_evidence.record import digest, read, require, rows


def direct(a):
    p, q, i, b, g, e = a[:, :6].T
    c = np.stack([p, q, np.ones(len(a))], axis=1)
    def residual(y):
        return y - c @ np.linalg.lstsq(c, y, rcond=None)[0]
    def corr(y, x):
        return np.corrcoef(y, x)[0, 1]
    def rho(y):
        return corr(residual(i), residual(y))
    def part(y):
        return np.cov(residual(i), residual(y))[0, 1] / (sd(residual(i))*sd(residual(b)))
    def sd(y):
        return np.std(y, ddof=1)
    def rms(y):
        return np.linalg.norm(y)/np.sqrt(len(y))
    v = [rho(b), rho(g), rho(e), part(g), part(e), corr(b, g), sd(b), sd(g), sd(e),
         sd(p), rms(e), rms(g), rms(e)/rms(g)]
    if a.shape[1] > 6:
        m, u, r = a[:, 6:].T
        v += [rho(m), rho(u), part(m), part(u), part(r), sd(m), sd(u), sd(r)]
    return v


def direct_lags(a, keep=slice(None)):
    current = a[1:,:6].copy()
    y = []
    for inv in (a[1:,2], a[:-1,2]):
        current[:,2] = inv
        pairs=current[keep]
        y.append(np.r_[np.corrcoef(pairs[:,2:].T)[0,1:], direct(pairs)[:3]])
    return y


class TestRealizedGap(unittest.TestCase):
    def test_controls_and_sign(self):
        rng = np.random.default_rng(128)
        a = rng.normal(size=(7,15,9))
        a[:, :, 5] = a[:, :, 4]-a[:, :, 3]
        a[:, :, 7] = a[:, :, 4]-a[:, :, 6]
        a[:, :, 8] = a[:, :, 6]-a[:, :, 3]
        for cols in (6, 9):
            x = a[:, :, :cols]
            np.testing.assert_allclose(rg.stats(x), [direct(line) for line in x], atol=2.e-12)
        np.testing.assert_allclose(rg.lagged(a), [direct_lags(v) for v in a], atol=2.e-12)
        keep=[1,3,*range(5,14)]
        np.testing.assert_allclose(rg.lagged(a,keep), [direct_lags(v,keep) for v in a], atol=2.e-12)
        a[:, :, 5] *= -1.
        with self.assertRaises(AssertionError):
            rg.stats(a)

    def test_horizon(self):
        levels = np.arange(100.)[None, :]+10.+np.arange(16)[:, None]*30
        z = dict(spot=levels, forward=levels*1.05, q=levels**2, inv=levels, physical=levels*5)
        a = rg.simulated(z, levels+.25)
        self.assertEqual(a.shape, (16,98,9))
        np.testing.assert_allclose(a[:, :, 4], np.diff(np.log(levels[:, 1:])))
        np.testing.assert_allclose(a[:, :, 5], np.log(levels[:, 2:]/(1.05*levels[:, 1:-1])))
        np.testing.assert_allclose(a[:, :, 6], np.log((levels[:, 1:-1]+.25)/levels[:, 1:-1]))
        self.assertEqual(rg.STARTS['rolling'], list(range(20,104)))
        self.assertEqual(rg.STARTS['late'][-1]+16, 108)
        flags = np.zeros((16, 120), bool)
        flags[3, 119] = True
        flags[1, 17] = True
        flags[5, 60] = True
        self.assertEqual(rg.indicators(flags, [44, 103]), dict(direct=2, prior=3, through=5, ever=6))

    def test_record(self):
        r = rg.validate(read(rg.OUT))
        self.assertEqual(sum(g['rolling']['n'] for g in r['groups'].values()), 4032)
        self.assertEqual(sum(g['early']['n'] for g in r['groups'].values()), 96)
        self.assertEqual(sum(g['late']['n'] for g in r['groups'].values()), 144)
        self.assertEqual(sum(g['rolling']['flags']['direct'] for g in r['groups'].values()), 15)
        self.assertFalse(r['estimation_ready'])
        self.assertEqual(r['observed']['lag']['10']['same_day'], [])
        self.assertEqual(list(r['observed']['lag']['10']['late']),['2024-07','2024-09','2024-11'])
        self.assertEqual(r['observed']['lag']['common']['positions'],[1,3,*range(5,14)])
        self.assertEqual(read(rg.pc.REF)['monthly']['2025-03']['seen_label'],'2025-04-11 10:45')
        self.assertEqual(r['observed']['lag']['end']['before'], 14)


def local(root, out):
    rep = rg.validate(read(out/'audit.json'))
    require(rep == read(rg.OUT), 'Not published summary')
    hashes = rep['local_sha256']
    raw = rows(out/'calendar.csv', hashes['calendar.csv'])
    sim = rows(out/'windows.csv', hashes['windows.csv'])
    require(len(raw) == 720 and len(sim) == 4032, 'Incomplete calendars')
    stamps={m:d['seen_label'] for m,d in read(rg.pc.REF)['monthly'].items()}
    keep=[1,3,*range(5,14)]
    all_obs = []
    for j, label in enumerate(rg.mj.LABELS):
        records = raw[15*j:15*(j+1)]
        a = []
        for month, v in zip(rg.PLAN['dates'], records, strict=True):
            expiry = str(np.datetime64(month, 'M')+1)
            require(v['month'] == month == v['quote'][:7] and v['expiry'][:7] == expiry
                    and v['label'] == label, 'Wrong month or case')
            p, q, i = (float(v[k]) for k in ('p','q','i'))
            spot, f, nxt = np.log([float(v[k]) for k in ('current', 'future', 'realized')])
            a.append([p,q,i,f-spot,nxt-spot,nxt-f])
        val = direct(np.array(a))
        all_obs.append(val)
        if j in [9,11,33,35]:
            name, _, slot = label.split('/')
            np.testing.assert_allclose(direct_lags(np.array(a)),
                                       rep['observed']['lag'][slot]['views'][name], atol=2.e-11)
            np.testing.assert_allclose(direct_lags(np.array(a),keep),
                                       rep['observed']['lag'][slot]['common_views'][name],atol=2.e-11)
            for v in records:
                t=str(np.datetime64(v['month'],'M')-1)
                require(v['preceding_release']==stamps[t], 'Mismatched inventory page time')
            ok=[k for k,(old,v) in enumerate(zip(records[:-1],records[1:],strict=True))
                if max(old['preceding_release'],v['preceding_release']) < v['quote']+' 15:00']
            require(ok == (keep if slot=='10' else list(range(14))), 'Unexpected timing')
        if j in [9,33]:
            known = rep['observed']['primary'][label]
            np.testing.assert_allclose(val, list(known['nominal'].values()), atol=2.e-12, rtol=0.)
            x = np.array(a)
            x[:, 4:] -= np.array([float(v['inflation']) for v in records])[:, None]
            np.testing.assert_allclose(direct(x), list(known['real'].values()), atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(np.percentile(all_obs, [0,50,100], axis=0).T,
                               list(rep['observed']['clocks'].values()), atol=2.e-12)
    known = {(r['group'], int(r['path']), int(r['start'])):r for r in sim}
    require(len(known) == 4032, 'Duplicate window')
    for group in rg.PLAN['groups']:
        archive = root/('宽域检查'+group)/'nodes.jsonl.gz'
        require(digest(archive) == read(rg.lr.OUT)[group]['nodes'], 'Changed records')
        with gzip.open(archive,'rt',encoding='utf8') as stream:
            data = {(v['index'], v['t']):v['result'] for line in stream
                    if (v:=json.loads(line))['tag']=='paths'}
        lag = {'early':[], 'late':[]}
        common={k:[] for k in rg.STARTS}
        for j in range(16):
            def level(t):
                cur = data[j,t]['current']
                # Contract commitments, distinct from the signed-flow reconstruction.
                stock = cur['inv']+.125*data[j,t+1]['x'][19]/.99
                return np.log([cur['spot'], cur['q'], stock])
            seq = []
            for t in range(21,119):
                p,q,i = level(t)-level(t-1)
                l = data[j,t]
                now, f, nxt, exp = np.log([l['current']['spot'], l['current']['forward'],
                                          data[j,t+1]['current']['spot'], l['forecast']])
                seq.append([p,q,i,f-now,nxt-now,nxt-f,exp-now,nxt-exp,exp-f])
            for start in range(20,104):
                x = direct(np.array(seq[start-20:start-5]))
                value=direct_lags(np.array(seq[start-20:start-5]),keep)
                for name,starts in rg.STARTS.items():
                    if start in starts:
                        common[name].append(value)
                for name in lag:
                    if start in rg.STARTS[name]:
                        lag[name].append(direct_lags(np.array(seq[start-20:start-5])))
                r = known[group, j, start]
                np.testing.assert_allclose([float(r[k]) for k in rg.FIELDS+rg.EXTRA], x,
                                           rtol=0., atol=2.e-10)
                bad = rep['groups'][group]['failures'][j]
                require(r['failed'] == str(any(start<=m<=start+16 for m in bad))
                        and r['prior'] == str(any(m<start for m in bad)), 'Failure status')
        for name, lagged in lag.items():
            np.testing.assert_allclose(np.median(lagged,0), rep['groups'][group][name]['lag'],
                                       rtol=0., atol=2.e-10)
        for name,panel in common.items():
            np.testing.assert_allclose(np.median(panel,0),rep['groups'][group][name]['common_lag'],
                                       rtol=0.,atol=2.e-10)
    print('Independent OLS: all 48 quote rules and 4032 realized windows reconciled.')


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--local':
        local(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        unittest.main()
