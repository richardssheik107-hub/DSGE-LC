import unittest
import numpy as np
from scripts.lc_evidence import dispatch_native_release as m


class Native(unittest.TestCase):
    def test_contract_slots_and_terminal(self):
        t=np.ones(3)
        row=dict(toll=t,own=3*t,q=4*t,prev=4*t,room=t,toll_room=.5*t,ore=t[:2],floor=.2*t[:2],
                 fresh_limit=.8,batch=8.,free=2.,free_floor=0.)
        values,error,peak,n=m.screen(row,np.log([1.2,1.,.8]),0.,True)
        self.assertEqual(n,len(m.RULES))
        d=dict(zip(m.RULES,values))
        self.assertEqual(d['short'][0],1.)
        self.assertEqual(d['protected'][0],0.)
        self.assertEqual(d['dedicated'][0],0.)
        self.assertEqual(d['pooled'][0],1.)
        self.assertAlmostEqual(d['pooled'][1],.6/12.)
        self.assertLessEqual(peak,1.e-10)
        self.assertEqual(error.tolist(),[False]*6+[True,False,False])

    def test_current_freedom_vs_inherited_free_stock(self):
        one=np.ones(3)
        row=dict(toll=one,own=3*one,q=4*one,prev=4*one,room=one,toll_room=one,ore=one[:2],
                 floor=one[:2],fresh_limit=1.,batch=7.,free=2.,free_floor=-1.e-15)
        v,d,_,_=m.screen(row,np.log([.9,.9,.9]),0.,True)
        a=dict(zip(m.RULES,v))
        self.assertEqual(a['gate'][0],1.)
        self.assertEqual(a['tail'][0],0.)
        self.assertTrue(d[-1])
        self.assertEqual(a['tail_new'][0],0.)
