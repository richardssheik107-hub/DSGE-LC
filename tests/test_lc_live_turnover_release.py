import unittest

import numpy as np

from scripts.lc_evidence import live_turnover_release as t


class CertificateReplay(unittest.TestCase):
    def test_dual_penalty_and_independent_primal(self):
        # Delta >= 0.5. A slightly excessive dual slope needs its finite-box penalty.
        A = np.array([[0.],[-10.]])
        b = np.array([7.,-5.])
        limit = np.array([.5])
        row = dict(primal='[0.5]',dual='[0,-0.11]',lower=.5,upper=.5,status='excluded')
        t.certificate(row,A,b,limit,1)
        for defect in (dict(primal='[0.4]'),dict(dual='[0,0]'),dict(lower=.55),dict(status='possible')):
            with self.assertRaises(ValueError):
                t.certificate(dict(row,**defect),A,b,limit,1)

    def test_public_does_not_claim_private_replay(self):
        self.assertEqual(t.validate(),dict(checks=3056,private='not requested'))
