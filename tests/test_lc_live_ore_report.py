import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import live_ore_report as report


class RouteComparison(unittest.TestCase):
    def test_relative_not_total(self):
        a = {k:np.ones(1) for k in ['spot','forward','q','physical','q_sc','q_mica','q_salt']}
        b = {k:v.copy() for k,v in a.items()}
        b['q_sc'] *= 2.
        b['q_mica'] *= .5
        b['spot'] *= 2.
        b['forward'] *= 3.
        v = report.features(b,a)
        np.testing.assert_allclose(v[[0,3,7,8]], np.log([2.,1.5,2./.75,4.]))

    def test_joint_excludes_route_recount(self):
        obs = np.arange(1.,127.).reshape(14,9)
        y = obs.copy()
        y[:,4:] = 0.
        score = report.score(obs,y)
        self.assertEqual(score['joint'],0.)
        self.assertEqual(score['output'],1.)
        with self.assertRaises(ValueError):
            report.score(obs[:-1],y[:-1])

    def test_no_best_subset(self):
        obj = report.validate(report.read(report.OUT))
        self.assertEqual(obj['keys'], report.KEYS)
        self.assertFalse(obj['missing'])
        self.assertEqual(len(obj['runs']),12)
        for r in obj['runs']:
            self.assertEqual(r['comparison'] is None,any(a['n']!=14 for a in r['results']))
        bad = deepcopy(obj)
        bad['runs'][0]['results'][0]['records'].pop()
        with self.assertRaises(ValueError):
            report.validate(bad)
