"""Synthetic calendar support and common-parameter amplitude tests."""
from itertools import product
from unittest import TestCase, main

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_recipe_amplitude as a


class Amplitude(TestCase):
    def test_backward_against_bruteforce_with_gap_and_delayed_address(self):
        rng = np.random.default_rng(431)
        days = [5,7,8]
        costs = [rng.random(n) for n in (4,8,4)]
        scores = []
        for z in product(range(2),repeat=6):
            first = 2*z[1]+z[2]
            delayed = 4*z[2]+2*z[3]+z[4]
            last = 2*z[4]+z[5]
            scores.append(sum(row[i] for row,i in zip(costs,[first,delayed,last],strict=True)))
        self.assertAlmostEqual(a.backward(costs,days,k=2),max(scores))
        self.assertAlmostEqual(a.reach.calendar_max(costs,days,k=2)[0],max(scores))

    def test_corners_and_shared_paths_are_distinct_from_iid_months(self):
        j = np.arange(8)
        first = np.tile((j==0).astype(float),8)
        second = -np.repeat((j==1).astype(float),8)
        rows = [np.column_stack((z,.2*z,.1*np.roll(z,1))) for z in (first,second)]
        dates = [5,6]
        base,w = a.norms([first,second],dates)
        self.assertLess(base['shared'],base['independent'])
        self.assertAlmostEqual(base['witness_sd'],np.std(w['realized']))
        corners,_ = a.corner_norms(rows,dates,.1)
        bound = max(r['shared'] for r in corners)
        for t1,t2 in product(np.linspace(-.1,.1,5),repeat=2):
            middle,_ = a.norms([x@np.array([1.,t1,t2]) for x in rows],dates)
            self.assertLessEqual(middle['shared'],bound+1.e-14)

    def test_expected_population_sd_preserves_overlaps(self):
        letters = np.arange(8.)
        rows = [np.column_stack((np.tile(letters,8),np.repeat(letters,8),np.ones(64))),
                np.column_stack((np.repeat(letters,8),np.tile(letters,8),np.ones(64)))]
        dates = [5,6]
        g,h = a.gram(rows,dates)
        v = np.array([1.,.3,.7])
        calendar, iid = [],[]
        for x,y,z in product(range(8),repeat=3):
            calendar.append(np.var([rows[0][8*x+y]@v,rows[1][8*y+z]@v]))
        for x,z in product(range(64),repeat=2):
            iid.append(np.var([rows[0][x]@v,rows[1][z]@v]))
        assert_allclose([v@g@v,v@h@v],[np.mean(calendar),np.mean(iid)],atol=1.e-12)
        self.assertLess(v@g@v,v@h@v)

    def test_mathematical_radius_has_conservative_crossing_bracket(self):
        dates = [5,6]
        rows = [np.tile(sign*np.array([1.,.2,.3]),(64,1)) for sign in (-1,1)]
        step = .0005
        base = a.norms([x[:,0] for x in rows],dates)[0]['shared']
        gradient = max(z['shared'] for z in a.corner_norms(rows,dates,step,True)[0])
        wanted = 2.
        result = a.radius(rows,dates,step,wanted,base,gradient)
        exact = (wanted-base-a.EPS)/gradient
        self.assertLess(result['excluded_radius'],exact)
        self.assertGreaterEqual(result['crossing_radius'],exact-1.e-8)
        self.assertLess(result['bound_at_excluded']+a.EPS,wanted)
        self.assertAlmostEqual(result['excluded_log_radius'],2.,places=8)

    def test_signed_diagnostics_do_not_certify_joint_parameters(self):
        rows = [('fake',0,[{},{}],[0.,0.]) for _ in range(175)]
        rows += [('fake',1,[{'leaf':1},{}],[0.,2.e-8])]
        item = a.qualification({'dir':{'0.0005':rows}})['dir']['0.0005']
        self.assertEqual((item['change'],item['exceeds'],item['paired']),([1,0],[0,1],175))
        self.assertFalse(item['globally_qualified'])


if __name__=='__main__':
    main()
