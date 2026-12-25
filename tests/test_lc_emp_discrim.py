"""Independent checks for #332. Portable tests need no plant series or private policy."""
import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from scripts.lc_evidence import emp_discrim as d
from scripts.lc_evidence.record import read, require, rows


def raw_maps(i, z):
    """Original real production and procurement, cash-free physical identities."""
    from tests import test_lc_emp_supply_audit as t
    m = t.es.anchor.Empirical(t.es.anchor.spec('mix'))
    active = t.FAMILIES[t.CASES[i][0]]
    center = np.r_[m.center, np.zeros(len(active))]
    center[14:16] = z['h'][:2]
    scale = np.r_[m.scale, np.full(len(active), .01)]
    x, a, shift = t.real_rows(m, center, scale, active, z, t.stencil(np.eye(len(center))))
    q = np.column_stack((a['q_sc'], a['q_mica'], a['q_salt']))
    hours = np.column_stack((a['a_sc'], a['a_mica']))
    own = q[:, :2]-a['toll'][:, None]*m.mix[:2]
    reserve = 1.+x[:, 25:27]+a['raw_buy']-own/m.feed0
    capacity = hours*(m.shares-m.mix*m.ded)[:2]*m.usable*(1.+shift[:, :2])
    A = t.drift(np.log(np.column_stack([q, a['raw_buy'], reserve, capacity, hours]))).T
    exact, _ = d.measurements(i, z)
    gap = float(np.max(abs(A-exact)))
    require(gap < 1.e-9, 'Independent real derivatives')
    return A, gap


def propagate(z, n, A, idx, signs):
    """Start with zero state covariance. Use direct convolution for observations."""
    T, W = z['T'], z['W']
    age = 20
    L = n+age
    K = len(A)
    active = [0, 1, 2, 3]+[4+j for j in d.es.PLAN['families'][d.es.CASES[idx][0]]]
    tape = signs[:, :L, active]
    cov = np.empty((n, K, n, K))
    X = np.zeros((d.N, L, K))
    V = np.zeros_like(T)
    Q = W@W.T
    H = W
    for t in range(L):
        V = T@V@T.T+Q
        X[:, t:] += tape[:, :L-t]@(A@H).T
        H = T@H
        if t>=age:
            col = V@A.T
            for j in range(t-age, n):
                cov[j, :, t-age, :] = A@col
                cov[t-age, :, j, :] = (A@col).T
                col = T@col
    cov = cov.reshape(n*K, n*K)
    J = np.diff(np.eye(n), axis=0)
    D = np.kron(J-J.mean(0), np.eye(K))
    rms = np.sqrt(np.diag(D@cov@D.T).reshape(n-1, K).sum(0)/(n-2))
    return X[:, age:], cov, rms


def tables(root, rec):
    require(read(root/'audit.json')==rec, 'Exact certificate')
    def read_table(name):
        return rows(root/name, rec['local_sha256'][name])
    def key(r):
        return int(r['levels']), r['regime'], float(r['noise']), r['view']
    signals = {(int(r['levels']), int(r['i'])):r for r in read_table('signal.csv')}
    main = {}
    for r in read_table('confusion.csv'):
        counts = np.array([int(r['as_'+str(j)]) for j in range(37)])
        i = int(r['i'])
        require(np.all(counts>=0) and counts.sum()==1024 and counts[i]==int(r['joint']) and
                counts[d.FAM==d.FAM[i]].sum()==int(r['family']) and
                (int(r['binary'])>=0)==(i in d.PURE) and (int(r['pair'])>=0)==(i in d.PURE),
                'Complete recovery rows')
        main[key(r), i] = r
    for r in rec['designs']:
        if r['bad']:
            require((key(r), 0) not in main, 'Rejected rows absent')
            continue
        for name, var in [('joint', 'joint'), ('family', 'family'), ('pure', 'family'),
                          ('binary', 'binary'), ('pair', 'pair')]:
            use = range(37) if name in ['joint', 'family'] else d.PURE
            hits = np.array([int(main[key(r), i][var]) for i in use])
            require(r['min_'+name]==hits.min() and r['pass_'+name]==(hits>=820).sum() and
                    abs(hits.mean()/1024-r['mean_'+name])<1.e-14, 'Unrounded classification totals')
    paired = read_table('paired.csv')
    for r in paired:
        n, regime, a, _ = key(r)
        i, kind = int(r['i']), r['kind']
        new = int(main[key(r), i][kind])
        ref = int(main[(int(r['vs']), regime, a, 'production'), i][kind])
        wins, losses = int(r['won']), int(r['lost'])
        require(0<=wins<=min(new, 1024-ref) and 0<=losses<=min(ref, 1024-new)
                and new-ref==wins-losses and float(r['delta'])==(wins-losses)/1024,
                'Matched differences')
        se = np.sqrt((wins+losses-(wins-losses)**2/1024)/(1024*1023))
        require(abs(float(r['mcse'])-se)<1.e-15, 'Paired integration error')
    require([len(signals), len(main), len(paired)]==rec['rows'], 'Private row counts')
    return signals, main


def audit(folder, root):
    rec = d.validate(read(d.OUT))
    signals, main = tables(root, rec)
    rng = np.random.default_rng(202612251507)
    signs = rng.choice([-1., 1.], size=(1024, 62, 8))
    errors = rng.choice([-1., 1.], size=(1024, 42, 3))
    gen = np.random.default_rng(202612251532)
    signs = np.concatenate((signs, gen.choice([-1., 1.], size=(1024, 42, 8))), axis=1)
    errors = np.concatenate((errors, gen.choice([-1., 1.], size=(1024, 42, 3))), axis=1)
    errors = np.concatenate((errors, gen.choice([-1., 1.], size=(1024, 84, 8))), axis=2)
    rules = [d.es.load(folder, j)[1] for j in range(37)]
    matrices, gaps = zip(*(raw_maps(i, z) for i, z in enumerate(rules)), strict=True)
    print('Max real measurement gap', max(gaps), flush=True)
    checked = 0
    for h in [22, 84]:
        k = 11 if h==22 else 3
        sims = [propagate(z, h, a[:k], i, signs) for i, (z, a) in
                enumerate(zip(rules, matrices, strict=True))]
        for i, (_, _, rms) in enumerate(sims):
            known = [float(signals[h, i][c]) for c in d.COL[:k]]
            np.testing.assert_allclose(rms, known, atol=2.e-10, rtol=1.e-8)
        for spec in rec['designs']:
            if spec['levels']!=h or spec['bad']:
                continue
            if spec['regime']=='relative' and spec['noise']!=.5:
                continue
            if spec['regime']=='level' and spec['view'] not in ('production', 'reserve', 'buy', 'usable'):
                continue
            key = (h, spec['regime'], spec['noise'], spec['view'])
            cols = d.VIEWS[spec['view']]
            # Second differences span the Helmert-contrast growth space.
            # The Jacobian is constant across the 37 candidate scores.
            R = np.kron(np.diff(np.eye(h), n=2, axis=0), np.eye(k)[cols])
            SD = [spec['noise']*(np.linalg.norm(rms[:3])/np.sqrt(6.)
                  if spec['regime']=='relative' else 1.) for _, _, rms in sims]
            x = np.vstack([((p+sd*errors[:, :h, :k]).reshape(1024, -1)@R.T)
                           for (p, _, _), sd in zip(sims, SD, strict=True)])
            scores = []
            for i, ((_, cov, _), sd) in enumerate(zip(sims, SD, strict=True)):
                require(abs(float(main[key, i]['level_sd'])-sd)<1.e-10, 'SD in log levels')
                V = R@cov@R.T+sd**2*(R@R.T)
                eig, U = eigh(V, driver='evd')
                require(eig.min()>0., 'Positive covariance')
                q = ((x@(U/np.sqrt(eig)))**2).mean(1)
                scores.append(np.log(eig).sum()+len(eig)*np.log(q))
            w = np.array(scores).T.reshape(37, 1024, 37)
            for i, y in enumerate(w):
                counts = np.bincount(y.argmin(1), minlength=37)
                saved = main[key, i]
                np.testing.assert_array_equal(counts, [int(saved['as_'+str(j)]) for j in range(37)])
                if 1<=i<=24:
                    pick = y[:, 1:25].argmin(1)
                    binary = (pick//12==(i-1)//12).sum()
                    left = (i-1)%12+1
                    pair = ((y[:, left+12]<y[:, left])==(i>12)).sum()
                    require(pair==int(saved['pair']) and binary==int(saved['binary']),
                            'Restricted classification')
            print('Independent classifications', key, flush=True)
            checked += 1
    print('Audited', checked, 'designs,', checked*37*1024, 'classifications')


class Discrimination(unittest.TestCase):
    def test_coverage(self):
        cert = d.validate(read(d.OUT))
        self.assertEqual(len(cert['designs']), 155)
        self.assertEqual(cert['replay'], 6)
        self.assertTrue(all(not s['bad'] for s in cert['designs']))
        self.assertTrue(all(s['view']=='production' for s in cert['designs'] if s['levels']==84))

    def test_rejected_shortcut(self):
        cert = deepcopy(read(d.OUT))
        cert['designs'][2]['pass_all'] = not cert['designs'][2]['pass_all']
        with self.assertRaises(ValueError):
            d.validate(cert)
        cert = deepcopy(read(d.OUT))
        cert['designs'][3]['level_noise_min'] = 0.
        with self.assertRaises(ValueError):
            d.validate(cert)

    def test_draws_prefix(self):
        a, b = d.draws()
        rng = np.random.default_rng(202612251507)
        np.testing.assert_array_equal(a[:, :62], rng.choice([-1., 1.], size=(1024, 62, 8)))
        np.testing.assert_array_equal(b[:, :42, :3], rng.choice([-1., 1.], size=(1024, 42, 3)))
        self.assertEqual(a.shape, (1024, 104, 8))
        self.assertEqual(b.shape, (1024, 84, 11))

    def test_zero_survey_variance(self):
        n = 6
        z = dict(W=np.eye(3), T=np.zeros((3, 3)), M=np.vstack([np.eye(3), np.zeros(3)]))
        D = d.sh.contrast(n)
        V, rms, pooled = d.covariance(z, D)
        C = np.kron(D@D.T, np.eye(4))
        np.testing.assert_allclose(V, np.kron(D@D.T, np.diag([1., 1., 1., 0.])))
        self.assertEqual(rms[-1], 0.)
        # Demeaned increments of white levels are negatively correlated.
        # Their expected finite-window sample variance is 2*n/(n-1).
        self.assertAlmostEqual(d.noise_sd('relative', .5, pooled), .5*np.sqrt(n/(n-1)))
        self.assertAlmostEqual(d.noise_sd('level', .005, pooled), .005)
        bad, _ = d.kernel(V, C, 0.)
        self.assertIsNone(bad)
        (W, _, _), _ = d.kernel(V, C, .005)
        np.testing.assert_allclose(W@(V+.005**2*C)@W.T, np.eye(len(W)), atol=2.e-11)

    def test_paired_losses(self):
        a = np.tile(np.arange(37)[:, None], (1, 1024))
        b = a.copy()
        a[2, 0], b[2, 1] = 3, 13
        cells = {(n, 'relative', .1, 'production'):a for n in [22, 42, 84]}
        cells[22, 'relative', .1, 'buy'] = b
        rows_ = [v for v in d.matched(cells) if v['view']=='buy' and v['i']==2 and v['vs']==22]
        self.assertEqual([(r['won'], r['lost']) for r in rows_], [(0, 1), (1, 1)])
        self.assertGreater(rows_[1]['mcse'], 0.)

    def test_all_survey_maps(self):
        # Small deterministic constructed rule. Supply responses alone need not
        # constitute a solution; build the end-balance rows directly.
        for i in (0, 9, 21, 33):
            m = d.es.Local(i)
            G = np.zeros((m.npositive, m.ns))
            G[19:21, 1] = .09
            G[22:24, 3] = -.07
            def columns(u):
                _, a = d.es.evaluate(m, dict(holdings=np.zeros(3), policy=G), u)
                return np.r_[d.es.observe(m, a)[0], np.log(1.+a['raw_end'][0])]
            # Make procurement respond to opening reserves. Target a 2/5
            # carryover so this artificial rule also has low local curvature.
            G[22:24, 25:27] = np.eye(2)
            b = np.stack([columns(v)[-2:].imag/1.e-25
                          for v in 1.e-25j*np.eye(m.ns)[25:27]], axis=1)
            G[22:24, 25:27] = -.60*np.linalg.solve(b-np.eye(2), np.eye(2))
            A = np.stack([columns(v).imag/1.e-25 for v in 1.e-25j*np.eye(m.ns)], axis=1)
            T = np.zeros((m.ns, m.ns))
            T[25:27] = A[-2:]/m.scale[25:27, None]
            z = dict(M=A[:-2], T=T, W=m.shock, G=G, h=np.zeros(3))
            maps, _ = d.measurements(i, z)
            np.testing.assert_allclose(maps[5:7], A[-2:])
            np.testing.assert_allclose(maps[9:11], G[19:21])
            self.assertEqual(bool(np.any(maps[7:9, 27:])), i in (9, 33))
            self.assertEqual(bool(np.any(maps[3:5, 27:])), i in (21, 33))


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        audit(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
