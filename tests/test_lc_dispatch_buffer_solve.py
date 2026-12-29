import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.lc_evidence import dispatch_buffer_report as report, dispatch_buffer_solve as solve
from scripts.lc_evidence.record import digest, read, write_json


class Toy:
    def __init__(self, step):
        self.step = step

    def measure(self, X, V):
        return dict(limit=abs(X), merit=abs(X))

    def eliminate(self, X, V):
        return self.step

    def trial(self, X, V, step, alpha):
        if abs(step*alpha)>1.:
            raise ValueError('outside')
        return X+step*alpha, V


class Solve(unittest.TestCase):
    def test_zero_reuse(self):
        x, _, out = solve.correct(Toy(3), 9.e-9, 1.)
        self.assertEqual((x,out['reason'],out['trials']), (9.e-9,'zero',[]))

    def test_failed_trial_saved(self):
        x, _, out = solve.correct(Toy(-2.),1.,1.)
        self.assertEqual(x,0.)
        self.assertEqual(out['trace'][1]['alpha'],.5)
        self.assertEqual(out['reason'],'internal')
        self.assertIn('outside',out['trials'][0]['rejected'])

    def test_no_descent(self):
        x, _, out = solve.correct(Toy(.5),1.,1.)
        self.assertEqual((x,out['reason'],len(out['trials'])),(1.,'no descent',11))

    def test_incomplete_policy_rejected(self):
        with tempfile.TemporaryDirectory() as path:
            p = Path(path)
            np.savez(p/'policy.npz',x0=np.array([0.]))
            write_json(p/'solve.json',dict(policy=digest(p/'policy.npz'),input={}))
            with self.assertRaisesRegex(ValueError,'attempted policy'):
                solve.load(p,{})

    def test_public(self):
        data = read(report.PUBLIC)
        self.assertFalse(report.verify(data)['eligible'])
        self.assertEqual(data['positive_predecessors'],4)
        self.assertEqual(data['positive_target_ends'],0)
        self.assertEqual(data['coverage']['corrected'],4)
        self.assertFalse(data['score']['gates']['failed_start_improved'])

    def test_intersection(self):
        data = read(report.PUBLIC)
        good = copy.deepcopy(data)
        good['score']['gates'] = {k: True for k in data['score']['gates']}
        self.assertTrue(report.eligibility(good))
        good['positive_trigger']=False
        self.assertFalse(report.eligibility(good))
        for key in ('accepted','pairs','signed','edges','retained'):
            bad = copy.deepcopy(data)
            bad['coverage'][key] -= 1
            with self.assertRaises(ValueError):
                report.eligibility(bad)
        bad = copy.deepcopy(data)
        bad['score']['gates']['score_go_forward']=True
        with self.assertRaisesRegex(ValueError,'intersection'):
            report.eligibility(bad)
