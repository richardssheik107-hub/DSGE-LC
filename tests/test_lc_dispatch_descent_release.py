from unittest import TestCase
from scripts.lc_evidence import dispatch_descent_release as test


class Search:
    def __init__(self, downhill):
        self.downhill=downhill

    def trial(self,x,v,step,alpha):
        if alpha==1.:
            raise ValueError('invalid state')
        return x,alpha

    def measure(self,x,v):
        return {'merit':.99 if self.downhill and v<.5 else 1.}


class FullDirection(TestCase):
    def test_no_equal_merit(self):
        v,report=test.search(Search(True),None,42,None,{'merit':1.})
        self.assertEqual(v,.25)
        self.assertTrue(report['accepted'])
        self.assertEqual(len(report['attempts']),3)

    def test_first_candidate_preserved(self):
        v,report=test.search(Search(False),None,42,None,{'merit':1.})
        self.assertEqual(v,42)
        self.assertFalse(report['accepted'])
        self.assertEqual(len(report['attempts']),11)
        self.assertEqual(report['attempts'][-1]['alpha'],2.**-10)
