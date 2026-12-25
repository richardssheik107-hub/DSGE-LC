import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import live_contract_effect as a


class RealQuote(unittest.TestCase):
    def test_identity(self):
        # log P, log basis, log F, log expected, log wedge, level premium / spot
        base = np.zeros((2,6))
        changed = np.tile([-.1,.15,.05,.08,.03,.1],(2,1))
        actual = np.asarray([[.05,.3,.15,.2],[.1,.12,.18,.04]])
        s = a.decompose(base,changed,actual)
        self.assertEqual(s['wins'],[0,2,2])
        g = s['contribution']
        self.assertAlmostEqual(sum(g[:2]),s['basis_delta'])
        self.assertAlmostEqual(sum(g[2:]),g[1])
        other = changed.copy()
        other[1,3] += .04
        with self.assertRaises(AssertionError):
            a.decompose(base,other,actual)

    def test_delivery_contract(self):
        q = [None,None,dict(spot=10,cpi=10,close2=11,code2='x'),
                       dict(spot=11,cpi=11,close1=12.1,code1='x')]
        y = a.market(q,'spot','close')
        np.testing.assert_allclose(y[:,[0,2]],0.,atol=1.e-12)
        q[3]['code1'] = 'y'
        with self.assertRaises(ValueError):
            a.market(q,'spot','close')

    def test_accounting(self):
        report = a.validate(a.read(a.OUT))
        bad = deepcopy(report)
        bad['cases'][1]['results'][0]['panels']['early']['quote']['spot_close']['contribution'][0] += .01
        with self.assertRaises(AssertionError):
            a.validate(bad)
