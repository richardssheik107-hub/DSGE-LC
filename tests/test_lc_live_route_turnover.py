import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import live_route_turnover as t


class Turnover(unittest.TestCase):
    def test_reporting_range(self):
        item = dict(month='2024-02',inventory=800.,other=755.,output=120.,half=.5,original=100.)
        route = {'2024-02':dict(sc_t=50.,mica_t=30.,salt_t=20.,recycle_t=15.,days=29)}
        for count in [3,4]:
            for unit in ['days','months']:
                designs = [t.design([item],route,count,unit,k) for k in t.SOURCES]
                raw,scaled,outer = designs
                for v in (raw,scaled):
                    self.assertTrue((v[3]>=outer[3]).all() and (v[4]<=outer[4]).all())
                self.assertAlmostEqual(scaled[3].sum(),120./(29. if unit=='days' else 1.))
                self.assertEqual(outer[0][0],755.)

    def test_proven_dual(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        # Monthly volume is equal on both dates. The gap of 4 needs an extra
        # allowance of 4/10 minus 0.2. Both dual rows use the normalized scale.
        stock = np.array([3.,7.])
        q = np.full(2,10.)
        params = SimpleNamespace(success=True,x=np.array([3./7.,0.,.2]),
                   ineqlin=SimpleNamespace(marginals=np.array([-.7,0.,0.,-.7])))
        with patch.object(t,'linprog',return_value=params):
            v = t.optimize(stock,stock,q,q[:,None],q[:,None],.2)
            self.assertEqual(v['result'],'excluded')
            self.assertAlmostEqual(v['lower'],.2)
            params.ineqlin.marginals *= 0.
            with self.assertRaises(ValueError):
                t.optimize(stock,stock,q,q[:,None],q[:,None],.2)

    def test_totals(self):
        r = deepcopy(t.validate(t.read(t.OUT)))
        r['checks'] += 1
        with self.assertRaises(ValueError):
            t.validate(r)
