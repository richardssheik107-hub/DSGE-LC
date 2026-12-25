import unittest

import numpy as np

from scripts.lc_evidence import live_route_split as t


class RouteSplit(unittest.TestCase):
    def test_one_route_at_a_time(self):
        for r,route in enumerate(t.ROUTES):
            v = np.r_[np.tile([.7,.2],8),0.]
            v[8+2*r] -= .1
            for direction in t.DIR:
                A = t.restrict(route,direction)
                self.assertEqual(bool(np.max(A@v)<=0),direction!='up')
            # The opposite sign at the second age invalidates both one-sided hypotheses.
            v[9+2*r] += .1
            for direction in t.DIR:
                self.assertEqual(bool(np.max(t.restrict(route,direction)@v)<=0),direction=='free')
            v[8+2*((r+1)%4)] -= .1
            self.assertGreater(max(t.restrict(route,'free')@v),0.)

    def test_counts_and_public_access(self):
        self.assertEqual(t.audit(),dict(checks=352,private='not requested'))
        r = t.read(t.OUT)
        for route,n in zip(t.ROUTES,[4,8,8,6],strict=True):
            group = [a['status'] for a in r['cases'] if a['route']==route]
            self.assertEqual([sum(a[i]=='possible' for a in group) for i in range(3)],[n,0,n])
            self.assertTrue(all(a[0]==a[-1] and a[1]=='excluded' for a in group))
        r['cases'][0]['status'][-1] = 'invalid'
        with self.assertRaises(ValueError):
            t.validate(r)
