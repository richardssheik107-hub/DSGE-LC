"""Synthetic selection and stop checks for the #582 iteration ledger."""
import unittest
from unittest.mock import patch

from scripts.lc_evidence import delivery_worker_progress as s


def entry(value, a=0.):
    return dict(alpha=a, step=a, squares=value*value, limit=value, layers=[value*value]+[0.]*4,
                worker_faces=[0]*5, raw=[value]*5, score=[value]*5, masks=['c'*64]*5, columns=[0]*5)


class Progress(unittest.TestCase):
    @patch.object(s.gate, 'gate', return_value='numerical')
    def test_halving(self,_):
        rec = dict(sign=7, limit=.9, reason='no_step', trace=[entry(1.), entry(.9, .5)])
        flags = s.indicators(rec, dict(checks=[]))
        self.assertEqual(flags['halved_limit'], 0)
        s.validate_summary(dict(cases=1,**flags),1)
        with self.assertRaises(ValueError):
            s.validate_summary(dict(cases=1,**flags),2)
        with self.assertRaises(ValueError):
            s.validate_summary(dict(flags,cases=1,cap=1),1)
        with self.assertRaisesRegex(ValueError, 'Stopping'):
            s.indicators(dict(rec,reason='cap'),dict(checks=[]))

    @patch.object(s.gate, 'gate', return_value='numerical')
    def test_backtrack(self,_):
        rec = dict(sign=1, limit=.2, reason='no_step', trace=[entry(1.),entry(.2,.5**14)])
        flags = s.indicators(rec,dict(checks=[]))
        self.assertEqual(flags['tiny_first'],1)
        self.assertEqual(flags['halved_limit'],1)
        with self.assertRaisesRegex(ValueError, 'accepted step'):
            s.indicators(dict(rec,trace=[entry(.19),entry(.2,1.)]),dict(checks=[]))

    def test_empty(self):
        zeros = dict.fromkeys(('cases',*s.gate.STATUS,*s.STOPS,*s.EVENTS),0)
        s.validate_summary(zeros,0)
        with self.assertRaisesRegex(ValueError,'Private'):
            s.release(s.ROOT)
