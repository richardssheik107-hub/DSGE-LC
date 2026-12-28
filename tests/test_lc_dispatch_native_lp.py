from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_native_lp as job


class NativeTransferTests(TestCase):
    def fixture(self, **changes):
        return dict(dict(lo=[2.,1.5,1.8],hi=[5.,4.,4.],t=[2.,2.,2.],u=[1.,1.,1.],
                         r=[2.,.5,2.],c=1.75,w=[1.2,.75,.5],B=10.25),**changes)

    def test_zero_transfer_and_individual_lower_bound(self):
        self.assertEqual(job.solve(**self.fixture(B=8.,c=0.)),0.)
        z = self.fixture(lo=[[3.7,1.5,1.8]],B=2.)
        self.assertAlmostEqual(job.solve(**z),.7)

    def test_aggregate_minimum_uses_both_resource_limits(self):
        z = self.fixture()
        self.assertAlmostEqual(job.solve(**z),1.75)
        # The middle route's ore limit is lower than its slot limit.
        self.assertAlmostEqual(job.solve(**self.fixture(r=[2.,1.,2.])),1.25)
        # Forcing more transfer into routes that cannot deliver it does not
        # restore feasibility or permit a breach of the aggregate cap.
        self.assertIsNone(job.solve(**self.fixture(c=1.74)))
        self.assertIsNone(job.solve(**self.fixture(w=[.2,.2,.2],c=10.)))

    def test_separate_infeasible_cases_and_input_types(self):
        self.assertIsNone(job.solve(**self.fixture(hi=[1.99,4.,4.],lo=[1.,1.5,1.8])))
        self.assertIsNone(job.solve(**self.fixture(lo=[4.,1.5,1.8],w=[0.,10.,10.],c=30.,B=1.)))
        for bad in (dict(r=[1.,2.]),dict(r=[[1.,2.,3.],[1.,2.,3.]]),dict(c=True),dict(w=[0.,-1.,1.]),
                    dict(B=[1.]),dict(u=[1.,np.nan,1.]),dict(lo=[1.,0.,1.]),dict(t=[1.,0.,1.])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                job.solve(**self.fixture(**bad))

    def test_rejects_solver_claim_without_primal_or_dual_witness(self):
        real = job.linprog

        def bad_primal(*args,**kwargs):
            result = real(*args,**kwargs)
            result.x[0] += 1.
            return result

        def bad_dual(*args,**kwargs):
            result = real(*args,**kwargs)
            result.ineqlin.marginals[:] = 0.
            return result

        with patch.object(job,'linprog',side_effect=bad_primal):
            with self.assertRaisesRegex(ValueError,'native primal'):
                job.solve(**self.fixture())
        with patch.object(job,'linprog',side_effect=bad_dual):
            with self.assertRaisesRegex(ValueError,'rebuilt dual'):
                job.solve(**self.fixture())
