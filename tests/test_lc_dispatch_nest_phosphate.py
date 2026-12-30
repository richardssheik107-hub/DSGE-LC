"""#948. Conditional anhydrous replacement, strict clocks and deflation."""
from copy import deepcopy
from unittest import TestCase

from scripts.lc_evidence import dispatch_nest_phosphate as m


class Phosphate(TestCase):
    def test_keep_doses_paired(self):
        doses = dict(zip(m.YEARS,[(.2,.9),(.3,.8),(.4,.7)],strict=True))
        gross,room = m.account([120,100,100],doses)
        self.assertEqual(gross,[100,90,80])
        self.assertEqual(room,[10,10,10])
        for bad in ([0,1,1],[1,float('nan'),1],[1,1]):
            with self.assertRaises(ValueError):
                m.account(bad,doses)

    def test_positive_gross_can_have_shortfall(self):
        doses = {k:(.25,.96) for k in m.YEARS}
        gross,room = m.account([30,100,10],doses)
        self.assertGreater(min(gross),0)
        self.assertLess(max(room),0)

    def test_full_original_dates_only(self):
        raw = {'2021-01-01','2021-01-04','2021-02-01','2021-04-01'}
        match = {'2021-01-01','2021-01-05','2021-02-01','2021-03-01','2021-04-01'}
        self.assertEqual(m.aligned(raw,match,m.months('2021-01','2021-03')),['2021-02'])

    def test_never_bridge_missing_month(self):
        def row(f,g):
            return dict(fp=f,gross={y:g for y in m.YEARS})
        sample = {'2021-03':row(1,2),'2021-05':row(3,1),
                  '2021-06':row(4,.9),'2021-07':row(4,2)}
        self.assertEqual(m.pattern(sample),dict(adjacent=2,opposite=1,flat=1))

    def test_deflate_before_intersecting(self):
        pairs = dict(a=[8,9,10],b=[20,21,22])
        self.assertTrue(m.intersection(pairs,dict(a=1,b=1))['empty'])
        self.assertEqual(m.intersection(pairs,dict(a=1,b=2)),
                         dict(max_lower=10,min_upper=10,empty=False))
        self.assertTrue(m.intersection(dict(a=[5,5,5],b=[5,5,5]),dict(a=1,b=2))['empty'])

    def test_no_missing_deflator_or_recipe(self):
        for cpi in ({},dict(a=0),dict(a=-1),dict(a=float('nan')),dict(a=1,b=1)):
            with self.assertRaises(ValueError):
                m.intersection(dict(a=[1,2,3]),cpi)
        with self.assertRaises(ValueError):
            m.intersection(dict(a=[1,2]),dict(a=1))
        self.assertFalse(m.intersection(dict(a=[-2,0,1]),dict(a=1))['empty'])

    def test_receipt(self):
        r = m.read(m.PUBLIC)
        self.assertEqual(m.verify(r),dict(train=True,full=True,later=True))
        bad = deepcopy(r)
        bad['groups']['train']['months'] += 1
        bad['hash'] = m.canonical({k:v for k,v in bad.items() if k!='hash'})
        with self.assertRaises(ValueError):
            m.verify(bad)
