import unittest
import numpy as np
from scripts.lc_evidence import dispatch_industry_opening_review as r


class Filters(unittest.TestCase):
    def test_supported_only(self):
        hit = r.metrics(np.ones((64,10)),np.ones(6),np.arange(64)<8)
        self.assertEqual([hit[k] for k in ('both','valid_both','joint_mark','all_six')],[64,8,8,8])
        self.assertEqual(hit['energy'],0.)

    def test_no_pooled_hits(self):
        m = np.ones((512,10))
        m[:256,1] -= .02
        m[256:,-2] += .02
        hit = r.metrics(m,np.ones(6),np.ones(len(m),bool))
        self.assertEqual((hit['both'],hit['physical'],hit['joint_mark']),(256,256,0))
