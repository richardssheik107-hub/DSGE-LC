from unittest import TestCase
import numpy as np
from scripts.lc_evidence import dispatch_utilization_release as rel


class SupportPanel(TestCase):
    def test_dates_do_not_inherit_branch_count(self):
        d=len(rel.TERMS+rel.METRICS)
        a,b=np.ones((64,3,d)),np.zeros((512,3,d))
        out=rel.group([(a,np.ones(64)),(b,np.zeros(512))])
        self.assertEqual(out['tail'],.5)
        self.assertEqual(out['tail_months'],1)
        self.assertEqual(out['lines']['sc']['total'],.5)
        self.assertEqual(out['gap']['total'],1.5)

    def test_no_hidden_line_compression(self):
        with self.assertRaises(ValueError):
            rel.primitive(dict(K=np.array([[1.,1.,1.1]])))
        with self.assertRaises(ValueError):
            rel.primitive(dict(K=np.ones((2,3)),future0=np.ones((2,3)),u=np.arange(6).reshape(2,3)))
