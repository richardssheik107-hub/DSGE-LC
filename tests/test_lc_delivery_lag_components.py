"""Calendar, exposure and zero-benchmark comparisons for #586."""
import unittest
import numpy as np
from scripts.lc_evidence import delivery_lag_components as d


class Substitution(unittest.TestCase):
    def test_days(self):
        self.assertAlmostEqual(d.day_effect('2024-03'),np.log(31/29))
        self.assertAlmostEqual(d.day_effect('2025-02'),np.log(28/31))
        self.assertEqual(d.day_effect('2025-01'),0.)

    def test_projection(self):
        x = np.arange(7.)
        y = -x
        self.assertEqual(d.incremental(x,y),dict(cross='negative',centered='negative',gain='negative'))
        self.assertEqual(d.incremental(x,.5*x)['gain'],'positive')
        self.assertEqual(d.incremental(x,np.zeros(7))['gain'],'zero')
        self.assertEqual(d.incremental(x,3*x)['gain'],'negative')
        with self.assertRaises(ValueError):
            d.incremental(x[:5],y[:5])

    def test_all_pairs(self):
        obs = np.arange(24.).reshape(6,4)/100.
        other = -obs
        z = d.at_dates(obs,other,np.linspace(-.1,.1,6))
        self.assertEqual(len(z['swaps']),6)
        self.assertEqual(z['swaps']['basis_relative'],'negative')
        self.assertEqual(z['swaps']['plan_execution'],'negative')
        self.assertEqual(z['swaps']['basis_plan'],'zero')
        d.validate(z,6)
        s = d.group([z]*21)
        d.verify_group(s,21)
        with self.assertRaises(ValueError):
            d.verify_group(s,22)

    def test_no_local_data(self):
        with self.assertRaises(ValueError):
            d.release(d.ROOT)
