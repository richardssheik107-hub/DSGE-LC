import unittest
from copy import deepcopy
import numpy as np
from scripts.lc_evidence import dispatch_v2_reference as ref


class DReference(unittest.TestCase):
    def test_projection_and_terminal(self):
        a = np.zeros((2,ref.N,2,32))
        a[0,1,0,19] = 1.e-10
        a[1,585,1,8] = -2.e-10
        z = ref.blocks(a)
        self.assertEqual((z[1,0,19],z[4,1,8]),(1.e-10,2.e-10))
        for bad in (a[:1],a[:,1:],a.astype('f4'),a[:,:,:,:31]):
            with self.assertRaises(ValueError):
                ref.blocks(bad)
        for value in (1.001e-8,-1.01e-8,np.nan,np.inf):
            a[1,-1,1,-1] = value
            with self.assertRaises(ValueError):
                ref.blocks(a)

    def test_census_and_twins(self):
        items = [dict(sign=i,branches=9360,peak=0.,receipt='ab'*32) for i in (9,8)]
        names = ['x%02d'%k for k in range(27)]+['lots','titles','securities','plan','news',
                 'uninterrupted','predetermined','inherited_h','cohort_carry','inherited_bonds','raw_material']
        a = dict(inputs=dict(day='2025-08',pair=4),checks=items,
                 errors=dict.fromkeys(names,0.),maxima=np.zeros((5,2,32)).tolist())
        ref.validate(('2025-08',4),a)
        for key,value in [('sign',10),('branches',9359),('peak',-1.),('receipt','00'*31)]:
            b = deepcopy(a)
            b['checks'][1][key] = value
            with self.assertRaises(ValueError):
                ref.validate(('2025-08',4),b)
        a['errors']['x26'] = 1.01e-10
        with self.assertRaises(ValueError):
            ref.validate(('2025-08',4),a)
        a['errors'].pop('x26')
        with self.assertRaises(ValueError):
            ref.validate(('2025-08',4),a)
