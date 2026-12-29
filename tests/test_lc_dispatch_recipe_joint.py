import copy
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_recipe_joint as j, dispatch_recipe_distance as d


class RecipeDecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = j.read(j.PUBLIC)

    def test_gate(self):
        j.verify(self.record)
        self.assertFalse(self.record['expand'])
        for mark in j.MARKS:
            self.assertEqual(self.record['comparison'][mark]['tests'],
                             dict(intensity=True,energy=True,stress=False,common=False,
                                  hits=True,witness=False))

    def test_different_addresses(self):
        z = np.zeros((64,6))
        z[:32,:4] = .1
        z[32:,4:] = .1
        a,k = j.summarize(z,np.full(6,.1))
        self.assertEqual((a['qs'],a['leg'],a['joint'],a['joint6']),(32,32,32,0))
        self.assertFalse(k.any())

    def test_direction(self):
        y = np.full(6,.003)
        z = np.tile(y,(64,1))
        z[:5,2] *= -1
        z[10:,5] *= -1
        a,k = j.summarize(z,y)
        self.assertEqual((a['joint'],a['witness'],a['leg']),(59,59,64))
        self.assertEqual(j.paired(k,np.roll(k,2)),dict(gained=2,lost=2,shared=57))

    def test_closed_band(self):
        y = np.zeros(6)
        z = np.zeros((64,6))
        z[:,4:] = .01
        self.assertEqual(j.summarize(z,y)[0]['joint6'],64)
        z[0,5] += 1.e-9
        self.assertEqual(j.summarize(z,y)[0]['joint6'],63)

    def test_missing(self):
        with self.assertRaises(ValueError):
            j.summarize(np.ones((63,6)),np.ones(6))
        z = copy.deepcopy(self.record)
        z['cases'][j.DATES[0]]['close']['pair']['lost'] = 1
        with self.assertRaises(ValueError):
            j.verify(z)
        with self.assertRaises(ValueError):
            j.verify(dict(self.record,expand=True))

    def test_distance(self):
        z = np.zeros((8,4))
        z[4:,0] = 1.
        y = np.zeros(6)
        np.testing.assert_allclose(d.split(z,y[:4]),[.5,.25,.25])
        self.assertEqual(j.summarize(z,y)[0]['energy'],.25)

    def test_no_reweighting(self):
        z = copy.deepcopy(self.record['cases'])
        for day in j.DATES:
            q = z[day]['close']
            q['ces']['stock'] = 0.
            q['ces']['common'] = 0.
            q['ces']['witness'] = q['pair']['gained'] = 1
        r,yes = j.compare(z)
        self.assertTrue(all(r['close']['tests'].values()))
        self.assertFalse(yes)
