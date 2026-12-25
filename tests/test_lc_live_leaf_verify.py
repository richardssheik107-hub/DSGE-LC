"""#400. Test independent leaf marginals against derivatives of the primitive bill."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as Namespace
import unittest

import numpy as np

from scripts.lc_evidence import live_leaf_verify as v
from scripts.lc_evidence.record import read, require


def synthetic():
    p = Namespace(inventory_survival=.97, alpha_q=.8, m_bar=.14,
                  ramp_weights=np.array([.2, .8]), adjustment_q=.4, beta=.99)
    m = Namespace(p=p, shares=np.array([.44, .33, .23]), ded=.16, mix=np.array([.6, .3, .1]),
                  c0=Namespace(q=.24), A=.33, slopes=np.array([.5, .9, .8]), b=2., usable=.8,
                  late=.3, tau=.45, e=.35, qref=.21, kR=.7, u=.6, share=.3, cscale=.4,
                  eta=2.5, chi=.3, k=.6, xi=.85, theta=.13)
    x = np.zeros((1, 27))
    x[0, [1, 5, 6, 9, 10, 18, 19, 20, 21, 22]] = [.2, .1, .45, .02, .03, .008, .12, .29, .3, .26]
    z = np.ones((1, 24))
    z[0, [0, 2, 4, 17, 19, 20, 21, 22, 23]] = [.25, .12, .6, .22, .29, .34, .28, .99, 1.06]
    dual = np.array([[.035, .02, .1, .04, 0., .03]])
    return m, x, z, dual


class LeafTests(unittest.TestCase):
    def test_full_marginal_payments(self):
        m, x, z, dual = synthetic()
        p = m.p
        q, a = z[:, 0], z[:, 19:22]
        ans = v.marginal(m, x, z, q, a, dual)
        x, z, dual, q, a = x[0], z[0], dual[0], q[0], a[0]
        k = x[6]+x[9:11]@p.ramp_weights
        rate = m.c0.q/m.A
        mu = p.alpha_q*rate**m.b
        cost = p.m_bar*np.exp(x[1])
        rho = m.kR*np.r_[np.log(z[22:24]), 0.]
        toll = ans['toll'][0]
        curvature = m.k+p.adjustment_q*(1.+p.beta)
        due = (1.-m.late)*z[2]+m.late*x[5]
        unassigned = ans['volume'][0]
        self.assertAlmostEqual(unassigned.sum()+toll, q)
        def bill(quantity, activity, contract, route):
            own = unassigned.astype(complex)
            own[route] += quantity-q-(contract-toll)
            client = contract*m.mix
            def line(mass, slots, slope, multiplier):
                drift = mass/slots-rate
                amount = slots*(rate*mu/(1.+m.b)+mu*drift+.5*slope*drift**2)
                return amount.sum()+multiplier@(mass-m.usable*slots)
            expense = line(own, activity*(m.shares-m.ded*m.mix), m.slopes, dual[:3])
            expense += line(client, activity*(m.ded*m.mix), mu*m.b/rate, dual[3:])
            expense += rho@own+cost*quantity+.5*m.xi*(contract-m.theta*q)**2
            expense += m.shares@(.5*m.chi*(activity-x[20:23])**2/k+
                                  k*m.cscale*(activity/k)**m.eta/m.eta)
            survived = p.inventory_survival*x[18]
            sell = quantity+survived-(z[17]-m.qref)-m.e*due/p.inventory_survival
            urgent = m.share*sell-survived
            self.assertGreater(urgent.real, 0.)
            return expense+.5*m.u*urgent**2+.5*curvature*quantity**2
        # Holding the penalty reference fixed matches the terminal boundary.
        # Any one own route can supply the marginal unit under equal augmented MC.
        h = 1.e-22
        for route in range(3):
            qder = bill(q+1j*h, a, toll, route).imag/h
            tder = bill(q, a, toll+1j*h, route).imag/h
            self.assertAlmostEqual(qder, ans['mc'][0]+ans['credit'][0]+curvature*q, places=12)
            self.assertAlmostEqual(tder, ans['gross'][0]-z[4]+.5*cost, places=12)
            revised = a.astype(complex)
            revised[route] += 1j*h
            ader = bill(q, revised, toll, route).imag/h
            self.assertAlmostEqual(ader/m.shares[route], ans['entry'][0, route], places=12)
        self.assertAlmostEqual(ans['net'][0], ans['gross'][0]-ans['credit'][0])

    def test_settlement_once(self):
        rng = np.random.default_rng(400)
        t = Namespace(policy=rng.normal(size=(24, 27)), m=Namespace(scale=rng.uniform(.2, 1., 27)),
                      center=rng.normal(size=27), h=np.array([.1, -.2, .1]))
        x, spot = rng.normal(size=(8,27)), rng.normal(size=8)
        corrected = x.copy()
        for j in range(2):
            corrected[:, 12+j] += (x[:, 14+j]-t.h[j])*(spot-x[:, 16])
        expected = ((corrected-t.center)/t.m.scale)@t.policy.T
        np.testing.assert_allclose(v.target(t, x, spot), expected, rtol=0., atol=1.e-13)
        np.testing.assert_allclose(v.target(t, x, x[:, 16]), ((x-t.center)/t.m.scale)@t.policy.T)

    def test_commodity_units_and_rents(self):
        m, x, z, dual = synthetic()
        q, a = z[:, 0], z[:, 19:22]
        old = v.marginal(m, x, z, q, a, dual)
        raised = dual.copy()
        raised[:, :3] += .01
        new = v.marginal(m, x, z, q, a, raised)
        np.testing.assert_allclose(old['rate'], new['rate'], rtol=0., atol=1.e-13)
        np.testing.assert_allclose(new['mc']-old['mc'], .01, atol=1.e-13)
        np.testing.assert_allclose(new['net']-old['net'], -.01, atol=1.e-13)
        raised[:, 3:] += .01
        same = v.marginal(m, x, z, q, a, raised)
        np.testing.assert_allclose(same['net'], old['net'], rtol=0., atol=1.e-13)
        np.testing.assert_allclose(same['entry']-old['entry'], -.01*m.usable, atol=1.e-13)


def local(study, mode, term, depth):
    live = study/'实据校核_20261225'
    t = v.src.system(v.src.args(study, mode, term))
    folder = live/f'末期调整A/{mode}_{term}/d{depth}'
    if depth == 0:
        ans = v.probe(t, folder, live/f'六期A/{mode}_{term}')
        require(ans['verified'], 'Probe audit')
        print('Independent fixed-state replay', ans['nodes'], ans['comparison'])
        return
    ans = v.verify(t, folder)
    json.dumps(ans, allow_nan=False)
    leaf = ans['leaf']
    require(ans['agrees'] and ans['verified']==read(folder/'audit.json')['passed'], 'Verdict')
    require(leaf['nodes']==8**depth and ans['branches']==16*(8**depth-1)//7, 'All branches')
    # Deliberately perturb quantities in memory only. Ceilings and untouched
    # outputs alone cannot certify the marginal conditions.
    with v.ZipFile(folder/'solution.npz') as source, \
         v.common.matrix(source, f'x{depth}', (8**depth,27)) as states, \
         v.common.matrix(source, f'v{depth}', (8**depth,32)) as decisions:
        for j in range(0, 8**depth, 1024):
            n = min(8**depth-j, 1024)
            x, controls = states(n), decisions(n)
            if j:
                continue
            for key, col in [('quantity', 0), ('activity', 19)]:
                changed = controls.copy()
                changed[:, col] += 1.e-4
                errors, *_ = v.controls(t, x, changed)
                require(errors[key]>1.e-8, 'Marginal perturbation')
    print(mode, term, depth, ans['verified'], 'raw and scaled', leaf['raw'], leaf['normalized'],
          'unconstrained', leaf['not_binding'], 'over', leaf['target_over'], 'equivalent',
          leaf['equivalence'], 'net minimum', leaf['net_min'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--local', type=Path)
    p.add_argument('--mode', choices=('free', 'near'), default='free')
    p.add_argument('--term', choices=('worker', 'shared'), default='worker')
    p.add_argument('--depth', type=int, choices=(0, 3, 4, 5, 6), default=3)
    args, rest = p.parse_known_args()
    if args.local:
        local(args.local, args.mode, args.term, args.depth)
    else:
        unittest.main(argv=[__file__, *rest])
