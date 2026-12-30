"""#950. Unit, calendar, interval and portable checks."""
from copy import deepcopy
from math import log
from unittest import TestCase

from scripts.lc_evidence import dispatch_nest_cell as m


class Cell(TestCase):
    def test_ratio_of_means(self):
        p = {'d1':100000,'d2':200000,'other':900000}
        c = {'d1':.4,'d2':.6}
        for e in 'AB':
            x = m.pair(p,c,['d1','d2'],e)
            self.assertAlmostEqual(x,.3)
            self.assertNotAlmostEqual(x,(.1/.4+.2/.6)/2)
            r = m.block([(2,x)],.65)
            self.assertAlmostEqual(r['high'][1],m.HI*.3)
            self.assertEqual((r['days'],r['inside']),(2,1))

    def test_no_calendar_substitution(self):
        for days,v in [(['a','a'],1.),(['a','b'],1.),([],1.),(['a'],0.),(['a'],float('nan'))]:
            with self.assertRaises(ValueError):
                m.pair({'a':1.},{'a':v},days,'B')

    def test_closed_endpoint(self):
        for edge in (m.HI,m.LO):
            x = m.block([(5,.125)],edge*.125)
            self.assertEqual(x['inside'],1)
            self.assertEqual(x['nearest_log'],0)

    def test_constant_interval(self):
        x = m.block([(10,.1),(20,.2)],.3)
        self.assertEqual((x['below'],x['inside'],x['above']),(1,0,1))
        self.assertAlmostEqual(x['any_constant_log'],log(2*m.LO/m.HI)/2)
        self.assertEqual(x['required_g_Wh'],[1.5,3.])
        self.assertGreater(x['nearest_log'],0.)

    def test_invalid_input(self):
        for z in ([],[(0,.1)],[(1,-1)],[(1,float('inf'))]):
            with self.assertRaises(ValueError):
                m.block(z,.5)

    def test_verified_and_altered_receipt(self):
        data = m.read(m.PUBLIC)
        self.assertEqual(m.verify(data)['dw'],0)
        for k,v in [('days',21),('inside',1),('nearest_log',0.)]:
            z = deepcopy(data)
            z['blocks']['dw']['d10'][k] = v
            z['hash'] = m.canonical({name:value for name,value in z.items() if name!='hash'})
            with self.assertRaises(ValueError):
                m.verify(z)
