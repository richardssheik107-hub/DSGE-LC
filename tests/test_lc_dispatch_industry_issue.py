"""Counting and stopping tests; third-leg cash and KKT identities tested separately."""
from unittest import TestCase
import numpy as np
from scripts.lc_evidence import dispatch_industry_issue as src


def ledger():
    shape = (176,2,9)
    z = {k:np.zeros(shape+(3,)) for k in ('gains','vertex','margin')}
    z.update({k:np.ones(shape) for k in ('J','slack')})
    z.update({k:np.zeros(shape) for k in ('jensen','risk','a')})
    z.update({k:np.zeros(shape,bool) for k in ('old_out','invalid')})
    z.update(out=np.zeros(shape+(3,),bool),errors=np.zeros(shape+(len(src.third.ERRORS),)),
             eligible=np.ones(shape,bool),u=np.zeros(shape+(8,)),
             depth=np.array([1+int(d=='2026-03') for d,k in src.ref.PAIRS]))
    return z


class SignedPanel(TestCase):
    def test_exit_layers(self):
        z = ledger()
        self.assertTrue(src.certify(z)['passed'])
        z['a'][:,:,0] = -1.
        z['a'][:,:,1:] = 2.
        groups = src.groups(z)
        self.assertTrue(np.all(groups['2026-03']['a']==2.))
        self.assertTrue(np.all(groups['2026-02']['a']==-1.))
        self.assertEqual(sum(len(v['a']) for v in groups.values()),232)

    def test_duplicate(self):
        z = ledger()
        z['a'][0,1,0] = .01
        self.assertFalse(src.certify(z)['passed'])

    def test_one_lost_parent(self):
        z = ledger()
        z['gains'][0,1,2,0] = 1.e-6
        with self.assertRaises(ValueError):
            src.certify(z)
        z['out'][0,1,2,0] = True
        packet = src.certify(z)
        self.assertFalse(packet['passed'])
        self.assertEqual(packet['layers'][1]['unsupported'],1)
