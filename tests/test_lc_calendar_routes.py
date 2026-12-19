"""Accounting checks for controls common to the growth-rate components."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import calendar_routes as c
from scripts.lc_evidence.record import read


class RouteCalendar(unittest.TestCase):
    def test_known_decomposition(self):
        dates = c.months(*c.PLAN['levels'])[1:]
        r = np.random.default_rng(57)
        rates = {k:r.uniform(.35,.7,33) for k in c.ACTIVE}
        tons = {k:rates[k]*100 for k in rates}
        tons['recycle'] = np.full(33,5.)
        t = sum(tons.values())
        z,w = c.parts(t,tons,rates)
        for kind in c.DESIGNS:
            for omit in (0,3,11):
                out = c.account(z['all'],dates,rates,z,w,kind,omit)
                self.assertAlmostEqual(out['all'],1.)
                self.assertAlmostEqual(out['sum_use'],1.)
                self.assertAlmostEqual(out['sum_base'],0.)
                self.assertLess(out['low'],1.)
                self.assertGreater(out['high'],1.)

    def test_invalid_rate(self):
        tons = {k:np.full(33,3.) for k in c.ROUTES}
        rates = {k:np.zeros(33) for k in c.ACTIVE}
        with self.assertRaises(ValueError):
            c.parts(sum(tons.values()),tons,rates)

    def test_receipt(self):
        x = c.validate(read(c.OUT))
        self.assertEqual(len(x['rows']),78)
        for field in ('rank','sum_use','sum_base','n','all','mica'):
            y = deepcopy(x)
            y['rows'][-1][field] += 1
            with self.assertRaises(ValueError):
                c.validate(y)
