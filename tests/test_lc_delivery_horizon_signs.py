import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from scripts.lc_evidence import delivery_horizon_signs as h


class Tests(unittest.TestCase):
    def test_rank_invariant_to_key_order(self):
        s = {str(30-j):dict(amount=.9,dates=[1]) for j in range(26)}
        s['21']['dates'].append(2)
        self.assertEqual(h.ordered(s),[(i,sorted(s)[i-1]) for i in (1,13,26)])
        s['22']['amount'] = 2.
        self.assertEqual(h.ordered(s)[-1][-1],'22')
        del s['22']
        with self.assertRaises(ValueError):
            h.ordered(s)

    def test_bad_hash_does_not_restart(self):
        row = dict(attempt='direct',dates=['A'])
        bad = dict(month='m',attempt='direct',stamp='unexpected')
        index = dict(ledger={'m':row},events=[bad])
        with patch.object(h,'digest',return_value='other'), patch.object(h.a,'load') as solver:
            with self.assertRaises(ValueError):
                h.seed(SimpleNamespace(ix=1,mode='free'),h.ROOT,row,'m',0,index)
            solver.assert_not_called()
        row['attempt'] = None
        self.assertIsNone(h.seed(None,None,row,'m',0,index))

    def test_missing_is_preserved(self):
        stamp = dict(rank=1,month='dummy')
        with patch.object(h,'private_directory'), patch.object(h,'write_json') as write:
            event = h.trial(None,h.ROOT,stamp,None)
        self.assertEqual(event['reason'],'missing_four')
        self.assertFalse(event['passed'])
        write.assert_called_once()

    def test_failed_twin_blocks_contrast(self):
        stamp = dict(rank=1,month='dummy',amount=.9,branch=1)
        t = SimpleNamespace(correct=lambda *a:([np.zeros(1)],[np.ones(1)]))
        with patch.object(h,'private_directory'),patch.object(h,'write_json'), \
                patch.object(h.a,'root'),patch.object(h.a.s.deep,'snapshot',return_value='stub'), \
                patch.object(h.audit,'test',return_value=[dict(passed=True),dict(passed=False)]):
            z = h.trial(t,h.ROOT,stamp,([],[],'seed'))
        self.assertFalse(z['passed'])
        self.assertEqual(z['reason'],'no_acceptance')
