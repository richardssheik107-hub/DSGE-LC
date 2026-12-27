import unittest
from unittest.mock import patch
from scripts.lc_evidence import dispatch_uniform_release as r


class UniformTest(unittest.TestCase):
    def test_no_release_on_partial_sample(self):
        q=dict(alternative=dict(passed=True),failures=[dict(pair=k) for k in (4,5)],numerical=[])
        a=[dict(pair=k,route='resolved' if k in (4,5) else 'rechecked',passed=k!=5,
                strict_min=.01,peak=1.e-11,worker=0.,bound=0) for k in range(8)]
        body=dict(id=645,source={},edges_per_sign=599184,signs_per_pair=2,passed=7,
                  attempts=a,uniform=None)
        with patch.object(r,'read',return_value=q),patch.object(r.previous,'verify'),patch.object(r,'source',return_value={}):
            r.verify(body)
            summary=dict(signs=[[-1]*4]*3,draws=[8]*3,changes=[[0.]*4]*2)
            with self.assertRaises(ValueError):
                r.verify(dict(body,uniform=summary))
            a[5]['passed']=True
            full=dict(body,passed=8,uniform=summary)
            r.verify(full)
            a[3]['strict_min']=0.
            with self.assertRaises(ValueError):
                r.verify(full)
