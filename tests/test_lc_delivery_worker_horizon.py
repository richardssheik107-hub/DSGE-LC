import unittest

from scripts.lc_evidence import delivery_worker_horizon as h


class Duration(unittest.TestCase):
    def test_preserve_failures(self):
        s = h.summarize([('numerical',None)]*4)
        h.validate_group(s,'control')
        self.assertIsNone(s['max_accepted_limit'])
        self.assertEqual(s['audited_accepted_edges'],0)
        self.assertEqual(h.status(dict(failure='ValueError'),[]),'numerical')
        with self.assertRaises(ValueError):
            h.summarize([('numerical', None)]*3)

    def test_cannot_keep_an_absent_worker_face(self):
        row = dict(before_four=0,at_four=1,at_five=0,retained_at_four=1,peak=1.e-10)
        out = h.summarize([('accepted',row)]+[('numerical',None)]*3)
        h.validate_group(out,'terminal_binding')
        with self.assertRaises(ValueError):
            h.validate_group(out,'control')
        with self.assertRaises(ValueError):
            h.validate_group(dict(out,max_accepted_limit=1.e-7),'terminal_binding')
        self.assertEqual(out['audited_accepted_edges'],149792)

    def test_short_trace_is_not_convergence(self):
        a = dict(key={'sign':1},limit=5.e-9,trace=[dict(limit=5.e-9)])
        with self.assertRaisesRegex(ValueError,'stopping rule'):
            h.status(a,[dict(sign=1),dict(sign=0)])

    def test_twin_records(self):
        with self.assertRaisesRegex(ValueError,'signed'):
            h.status(dict(key={'sign':1},limit=0.,trace=[dict(limit=0.)]),[])
        with self.assertRaisesRegex(ValueError,'Private'):
            h.release(h.ROOT)
