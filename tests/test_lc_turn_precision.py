"""Portable tests of event timing, C projection terms, budget transfer and report integrity."""
from decimal import localcontext
import unittest

import numpy as np

from model.dsge.local_projection import LocalProjection
from scripts.lc_evidence import turn_precision as study
from scripts.lc_evidence.record import read

hp = study.high
sim = study.sim


class TurnPrecision(unittest.TestCase):
    def test_event_history(self):
        selected = [t for t in sim.tail.tasks() if t[2] == 1013]
        self.assertEqual([t[1] for t in selected], list(range(7)))
        for mode, _, k, prior, seed, tape in selected:
            self.assertEqual((mode, k, prior, seed), ('switch', 1013, 85, 202612202819))
            self.assertEqual([prior//16, prior % 16]+tape[0].tolist(), [5]*63+[10, 13, 5, 14, 1])
            self.assertEqual(np.flatnonzero(tape[0] != 5)[0]+3, 64)
        self.assertEqual(list(sim.DATES), list(range(63, 69)))

    def test_C_basis_order(self):
        fit = sim.tail.joint.new.trainer.fit
        z = np.r_[np.linspace(-0.35, 0.1, 13), 1.]
        det = np.array([0.73, 1.12, 0.83])
        with localcontext() as ctx:
            ctx.prec = 60
            common, u, active = hp.basis(list(map(hp.dec, z)), list(map(hp.dec, det)))
            sq, cubes = hp.enrich(active, u)
        z, det = z[None], det[None]
        i, f = fit.features(z, det, 'C')
        for actual, binary in [(common, fit.w.basis(z, det)), (sq, fit.w.enrich(z, det)),
                               (sum(cubes.values(), []), i), (cubes[5], f)]:
            np.testing.assert_allclose(np.array(actual, float), binary[0], rtol=2e-14, atol=1e-20)

    def test_transitions(self):
        # Perturb the lag, holdings, hedges, price and construction queue at one toy input.
        m = LocalProjection()
        x = m.pack_state(m.s0)
        x[:4] = [-0.02, 0.012, 0.025, -0.017]
        x[4:11] *= np.linspace(0.95, 1.05, 7)
        x[11:16] = [-0.071, -0.211, -0.032, 0.13, -0.09]
        x[16] *= 0.985
        v = m.positive_anchor.copy()
        v[:11] *= np.linspace(0.9, 1.1, 11)
        positions = np.array([0.16, -0.1, -0.06])
        y = dict(zip(hp.FULL, map(hp.dec, [*v[:11], *positions[:2]]), strict=True))
        probe = object.__new__(hp.Reprice)
        probe.p = m.p
        probe.eps = [list(map(hp.dec, row)) for row in m.eps]
        probe.a, probe.b = map(hp.dec, m.p.ramp_weights)
        with localcontext() as ctx:
            ctx.prec = 60
            out = list(probe.successors(list(map(hp.dec, x)), y))
        binary = m.successors(x[None], m.recover(x[None], v[None], positions[None]))[0]
        np.testing.assert_allclose(np.array(out, float), binary, rtol=0, atol=3e-15)
        self.assertEqual(binary.shape, (16, 17))

    def test_symmetric_attribution(self):
        # Two orders average the interaction term equally.
        self.assertEqual(study.split(1., 7., 3., 11.), (7., 3.))
        self.assertEqual(study.split(11., 3., 7., 1.), (-7., -3.))

    def test_joint_minimum(self):
        from scripts.lc_evidence.turn_precision_balance import nearest
        # Both blocks have an exact match, but at different reference rows.
        z = np.zeros(13)
        ref = np.zeros((2, 13))
        ref[0, 0], ref[1, 11] = 3., 2.
        v = nearest(ref, z)
        self.assertEqual((v['real'], v['assets'], v['full']), (0., 0., 2.))
        self.assertEqual(v['unmatched'], 1.)
        self.assertEqual(v['asset_share'], 1.)
        ref[1, 0] = 4.
        v = nearest(ref, z)
        self.assertEqual(v['unmatched'], 0.)
        self.assertEqual(v['asset_share'], 0.)

    def test_report(self):
        r = study.validate(read(study.OUT))
        self.assertEqual([t['first'] for t in r['paths']], [59, 68, 58, 67])
        self.assertEqual(r['detail']['points'], 48)
        self.assertTrue(all(t['gate_distance'] > 1e4*t['rounding_gap'] for t in r['precision']))
        self.assertEqual(len(r['local_sha256']), 10)
        r['precision'][0]['rebuilt'] = 1e-8
        with self.assertRaises(ValueError):
            study.validate(r)

    def test_reject_wrong_rule_or_date(self):
        r = read(study.OUT)
        r['plan']['policy']['C'] = r['plan']['policy']['B']
        with self.assertRaises(ValueError):
            study.validate(r)
        r = read(study.OUT)
        r['paths'][3]['rejected'][0] -= 3
        with self.assertRaises(ValueError):
            study.validate(r)


if __name__ == '__main__':
    unittest.main()
