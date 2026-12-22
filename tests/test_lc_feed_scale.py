"""Independent finite calendar and free-stock support checks. Optional --local BASE."""
import sys
import unittest
from math import log
from pathlib import Path
from statistics import variance

import numpy as np
from scipy.optimize import linprog

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lc_evidence import feed_scale as sc
from scripts.lc_evidence.record import close, months, read, require


def responses(name):
    """Solve all 99 columns with a stacked system. No injection into the last 16."""
    fr, st = sc.fr, sc.st
    a = fr.fa.Access(*fr.CASES[name])
    m = a.m
    rhs = np.zeros((69, a.width, 99))
    rhs[0,:3,:3] = np.diag(np.asarray(m.p.shock_scales[:3])/m.scale[:3])
    schedule = np.zeros((69,16,2))
    for i, (lead, length) in enumerate(st.SC):
        schedule[lead:lead+length,i,0] = .01
        schedule[lead+1:lead+length+1,i,1] = .01
    np.testing.assert_array_equal(schedule, st.calendar())
    for region, j, signals in [(slice(83), fr.derivatives(a), np.delete(fr.forcing(),3,axis=1)),
                               (slice(83,99), st.derivatives(a), schedule)]:
        obs = signals.transpose(0,2,1)
        rhs[1:,:m.ns,region] = j['td'] @ obs[:-1]
        rhs[:-1,m.ns:,region] = -j['fd'] @ obs[:-1] - j['fdp'] @ obs[1:]
    z = a.factor(68).solve(rhs.reshape(-1,99)).reshape(rhs.shape)
    # The control is log(Q_ref + I). Undo this normalization before dividing by I.
    close(m.positive_anchor[17], m.qref+m.c0.inventory, 1.e-12)
    inv = z[:,m.ns+17]*m.positive_anchor[17]/m.c0.inventory
    return z[:,m.ns+4], inv, m.c0.inventory/m.c0.q


def centered_variance(price, lo, hi):
    """Sum sample variances of date-specific columns, including pre-window innovations."""
    p = np.diff(price, axis=0, prepend=0.)
    result = np.zeros(p.shape[1])
    for t in range(hi):
        moved = np.zeros_like(p)
        moved[t:] = p[:len(p)-t]
        result += np.var(moved[lo:hi], axis=0, ddof=1)
    return result

def check_terms(name, scale, stage, market, src):
    price, inv, free = responses(name)
    old = scale['cases'][name]
    close(free, old['free_over_q'], 1.e-12)
    high = 0.
    for w, (lo,hi) in sc.qa.PERIODS.items():
        g, _ = sc.data(name, w, stage, market, src)
        np.testing.assert_allclose(centered_variance(price,lo,hi), g[:,0], atol=1.e-15, rtol=1.e-8)
        # The latest observation is hi-1. Its adverse tape is chronological,
        # from the oldest surviving innovation to the current innovation.
        signs = np.where(inv[:hi][::-1] > 0., -1., 1.)
        loss = -np.einsum('ij,ij->j', signs, inv[:hi][::-1])
        prior = old['windows'][w]['terms']
        for tag, expected in [('range_bound', loss**2), ('rms', (inv[:hi]**2).sum(axis=0))]:
            np.testing.assert_allclose(expected, prior[tag], atol=1.e-12, rtol=1.e-9)
            high = max(high, float(np.max(abs(expected-prior[tag]))))
    return high


def local(base):
    v, stage = sc.validate(read(sc.OUT)), read(sc.st.OUT)
    market, src, _ = sc.ff.sources()
    panel = sc.qa.bridge.tp.tc.costs.panel(base)
    series = [z for z in panel if '2024-05' <= z['month'] <= '2025-08']
    require([z['month'] for z in series] == months('2024-05','2025-08'), 'Calendar')
    price = [log(float(z['spot'])/float(z['cpi'])) for z in series]
    changes = [b-a for a,b in zip(price, price[1:])]
    for w, n in [('short',11), ('extended',15)]:
        close(variance(changes[:n]), v['price_variance'][w], 1.e-12)
    errors = [check_terms(name, v, stage, market, src) for name in v['cases']]
    print('Signed price panel, designs, maximum discrepancy', len(errors), max(errors))


class ScaleCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = sc.validate(read(sc.OUT))
        cls.stage = read(sc.st.OUT)
        cls.market, cls.src, _ = sc.ff.sources()

    def test_levels(self):
        self.assertEqual(sc.qa.PERIODS, {'short':[53,64], 'extended':[53,68]})
        for name in ['same_all_peak_4_joint_direct', '214_buffer_peak_1_plants_buffer']:
            check_terms(name, self.v, self.stage, self.market, self.src)

    def test_lower_certificates(self):
        verified, small = 0, []
        for key, case in self.v['cases'].items():
            for w, block in case['windows'].items():
                g, t = sc.data(key, w, self.stage, self.market, self.src)
                price = self.v['price_variance'][w]
                amounts = g[:,[1,7,6]]/g[:,0,None]-t[[1,7,6]]
                norm = np.array([t[1], np.sqrt(t[1]), t[6]])
                for label, pair in block['floors'].items():
                    if pair is None:
                        continue
                    # For x on the simplex, feasible moments imply x @ deviations <= 0.
                    # Thus max over nonnegative multipliers of min(column + penalty)
                    # gives an independent dual for the reported minimization.
                    deviations = np.column_stack([amounts, -amounts])-float(label)*np.tile(norm,2)
                    for part, answer in pair.items():
                        c = price*np.asarray(block['terms'][part])/g[:,0]
                        fit = linprog(np.r_[-1.,np.zeros(6)], np.c_[np.ones(len(g)), -deviations], c,
                                      method='highs-ipm', bounds=[(None,None)]+[(0,None)]*6,
                                      options={'primal_feasibility_tolerance':1.e-9,
                                               'dual_feasibility_tolerance':1.e-9})
                        self.assertTrue(fit.success)
                        lower = np.min(c+deviations@fit.x[1:])
                        x = np.array([answer['x'].get(str(i),0.) for i in range(99)])
                        self.assertLess((x@deviations).max(), 1.e-8)
                        self.assertAlmostEqual(x.sum(), 1., places=9)
                        self.assertGreaterEqual(x.min(), -1.e-12)
                        self.assertAlmostEqual(x@c, lower, places=7)
                        self.assertAlmostEqual(answer['ratio']**2, lower, places=7)
                        # Undo the centered-price normalization to recover shock amplitudes.
                        variance_j = price*x/g[:,0]
                        self.assertAlmostEqual(g[:,0]@variance_j, price, places=10)
                        if part == 'range_bound':
                            width = np.sqrt(variance_j*np.asarray(block['terms'][part])).sum()
                            self.assertAlmostEqual(width, answer['upper'], places=8)
                            self.assertGreaterEqual(width+1.e-9, np.sqrt(lower))
                            if answer['ratio'] <= 1.:
                                small.append((key,w,label))
                        verified += 1
        self.assertEqual(verified, 100)
        self.assertEqual(set(small), {(k,'short','0.05') for k in
                         ['same_all_peak_4_joint_direct','same_all_peak_4_plants_direct']})


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--local':
        local(Path(sys.argv[2]))
    else:
        unittest.main()
