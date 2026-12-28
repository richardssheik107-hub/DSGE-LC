import unittest
import numpy as np
from scripts.lc_evidence import dispatch_sequence_release as m


class Pairs(unittest.TestCase):
    def test_no_gap_or_reset(self):
        days=[m.DAYS[i] for i in m.pairs()]
        self.assertEqual(len(days),20)
        self.assertNotIn('2025-03',days)
        self.assertTrue(set(m.EVENTS)<=set(days))
        keys=(*m.rows.MARKET,*m.rows.ROUTES)
        z={k:np.full((2,2),.1) for k in keys}
        y={k:np.full(2,.1) for k in keys}
        y.update(days=np.zeros(2),primary=y['output'])
        z['spot'][0,0]=-.1
        z['basis'][1,1]=-.1
        report=m.score(z,y)
        self.assertEqual(report['first'],.5)
        self.assertEqual(report['second'],.5)
        self.assertEqual(report['both'],0.)
        self.assertEqual(report['pq'],.5)

    def test_same_path_divergence_and_reversal(self):
        z={k:np.ones((4,2)) for k in m.rows.FIELDS}
        z['mica'][1:,0]=-1.
        z['stock'][2:,0]=-1.
        z['spot'][3,1]=-1.
        z['toll_sc'][2:,0]=2.
        z['prev_q']*=4.
        z['gate']*=2.
        d=m.event(z,np.zeros(2))
        self.assertEqual(d['split'],.75)
        self.assertEqual(d['draw'],.5)
        self.assertEqual(d['toll_growth'],.5)
        self.assertEqual(d['daily'],.25)
        self.assertEqual(m.flow(z,np.zeros(2))['physical'],0.)
