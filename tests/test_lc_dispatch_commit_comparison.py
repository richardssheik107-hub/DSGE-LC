import unittest

from scripts.lc_evidence import dispatch_commit_comparison as c


class Paired(unittest.TestCase):
    def test_physical(self):
        self.assertEqual(c.check(dict(code='physical'),[0]*4,None),0)
        with self.assertRaises(ValueError):
            c.check(dict(code='physical'),[1,0,0,0],None)

    def test_prior(self):
        self.assertEqual(c.check(dict(code='prior'),[1]*4,None),0)
        with self.assertRaises(ValueError):
            c.check(dict(code='prior',value=1.),[1]*4,None)

    def test_open(self):
        ok = dict.fromkeys(c.prior.CHECKS,0.)
        ok.update(lower_bound=0.)
        case = dict(code='open',coupled=ok,minimum={**ok,'lower_bound':.03},value=.03)
        self.assertEqual(c.check(case,[1,1,1,0],None),3)
        with self.assertRaises(ValueError):
            c.check({**case,'value':.04},[1,1,1,0],None)
        with self.assertRaises(ValueError):
            c.check(case,[1,0,1,0],None)

    def test_nested(self):
        case = dict(code='owner',subset=True)
        self.assertEqual(c.check(case,[1,0,1,0],case),0)
        with self.assertRaises(ValueError):
            c.check(case,[1,0,1,0],dict(code='open'))

    def test_equal_weight(self):
        one = [dict(code='open',inner=False,lower=0.)]
        two = [dict(code='owner')]
        first,second = (c.stats(rows,0) for rows in ([one]*64,[two]*128))
        ledger = {k:dict.fromkeys(c.MODES,p) for k,p in zip(('a','b'),(first,second))}
        s = c.aggregate(ledger,tuple(ledger))
        self.assertEqual(s['unrestricted']['supported'],dict(windows=1,counts=[1,8,64],share=.5))
        self.assertEqual(s['physical_logs']['positive'],0)
        self.assertEqual(first['minimum'],0.)
        self.assertIsNone(second['minimum'])

    def test_boundary(self):
        a = dict(owner_ok=True,buyer_ok=True,flow_ok=True,boundary=False)
        self.assertTrue(c.whole(dict(actual=a)))
        for key in a:
            self.assertFalse(c.whole(dict(actual={**a,key:not a[key]})))

    def test_public(self):
        report = c.read(c.PUBLIC)
        c.verify(report)
        report['windows'][c.DAYS[0]]['unrestricted']['positive'] += 1
        with self.assertRaises(ValueError):
            c.verify(report)
