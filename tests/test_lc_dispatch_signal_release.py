import unittest
import numpy as np
from scripts.lc_evidence import dispatch_signal_release as s


class OpeningChanges(unittest.TestCase):
    def test_single_signal_projection_and_ledger(self):
        terms={}
        for k in range(3):
            z=[k-1.,1.-k]
            terms[k]=dict(unchanged=[0.,0.],request=z,gap=z,slope=np.eye(2).tolist(),radii=[1.,1.],
                          response=dict(unit_jacobian=np.eye(2).tolist(),
                                        nearest=dict(achieved=z.copy(),control=z.copy(),unit_control=z.copy())))
        values=s.coordinates(terms,list(range(3)))
        np.testing.assert_array_equal(values['plan'][:,1],np.zeros(3))
        np.testing.assert_array_equal(values['basis'][:,0],np.zeros(3))
        y=values['both']
        record=s.describe(dict(values,observed=y,lag=y,dispatch=.5*y))
        np.testing.assert_allclose(list(record['changes'].values()),[-1./3.,-1./3.,0.,.5])
        np.testing.assert_allclose(record['total_loading'],[.5,.5])
        terms[2]['response']['nearest']['control'][0]=.2
        with self.assertRaises(AssertionError):
            s.coordinates(terms,list(range(3)))
