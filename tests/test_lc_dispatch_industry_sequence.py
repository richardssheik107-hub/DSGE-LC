import unittest
import numpy as np
from scripts.lc_evidence import dispatch_industry_sequence as s


class SameTree(unittest.TestCase):
    def test_dates(self):
        c = s.calendar()
        self.assertEqual([c[d] for d in ['2025-03','2026-02','2026-03','2026-04']],[1,3,2,3])

    def test_contemporaneous(self):
        a = np.array([[[1,0]],[[0,1]]],bool)
        self.assertEqual(s.classify(a),dict(reason='same_month',individual=True,incompatible=True))

    def test_continuation(self):
        a = np.array([[[1,1],[0,1]],[[1,0],[1,1]]],bool)
        self.assertEqual(s.classify(a),dict(reason='continuation',individual=True,incompatible=True))
        a[:,:,1] = False
        self.assertEqual(s.classify(a)['reason'],'coordinate')

    def test_dictionary(self):
        a = np.array([[[1,1],[1,-1]],[[1,1],[1,-1]],[[0,1],[1,-1]],[[-1,1],[1,-1]]])
        self.assertEqual(s.dictionary(a),2)
        self.assertEqual(s.dictionary(a*0),0)
