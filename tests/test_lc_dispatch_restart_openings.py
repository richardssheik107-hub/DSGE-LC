from copy import deepcopy
import unittest
import numpy as np
from scripts.lc_evidence import dispatch_restart_openings as m


class Openings(unittest.TestCase):
    def test_sweep(self):
        v=np.ones(4,dtype=bool)
        u=np.zeros_like(v)
        frame=[[(19.,21.,v),(21.,28.,u)],[(19.,21.,u),(21.,28.,v)]]
        self.assertEqual(m.maximum(frame,2),[4,1])
        self.assertEqual(m.maximum(frame+[[ (19.,28.,v) ]],2),[8,2])
        with self.assertRaises(ValueError):
            m.maximum([[(19.,20.,v),(21.,28.,v)]],2)

    def test_direction_and_joint(self):
        p=np.tile([-.1,-.2,-.3,.1,.2,.3],(64,1))
        p[0,0]=.1
        p[1,5]=-.3
        parts=np.zeros((64,4,4))
        parts[2,1,0]=-.025
        parts[3,2,0]=.04
        targets={k:np.array([[-.1,-.2,-.3,.1,0.,0.],[.1,.2,.3,0.,0.,0.]]) for k in m.MARKS}
        r=m.masks(p,parts,targets,np.array([[.7,.8],[1.3,1.4]]))
        self.assertEqual(r['both'].sum(),62)
        self.assertEqual(r['spot_stock_band'].sum(),62)
        self.assertEqual(r['close_april'].sum(),60)
        self.assertTrue(r['settle_up'][2] and r['settle_down'][3])

    def test_frozen(self):
        z=m.read(m.PUBLIC)
        self.assertTrue(m.verify(z))
        for k in ('unresolved','separated'):
            u=deepcopy(z)
            u['results'][k]=0
            with self.assertRaises(ValueError):
                m.verify(u)
