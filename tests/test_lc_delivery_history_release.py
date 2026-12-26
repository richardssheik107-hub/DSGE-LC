import unittest
from unittest.mock import patch

from scripts.lc_evidence import delivery_history_release as r


class Release(unittest.TestCase):
    def test_disclosure(self):
        r.validate_counts({'primary': {'-1,0': 12, 'total': 'negative', 'extra': None}})
        for k,v in [('month','2024-08'),('2025-06',1),('20250401',2),('ledger',[1]),('cost',1.234),
                    ('hash','abc123'),('n',True),('n',-1)]:
            with self.assertRaises(ValueError):
                r.validate_counts({k:v})

    def test_audit(self):
        v = dict(trials=26,accepted_first=26,confirmed=26,branches=26*74896,max_raw=1e-11,max_scaled=1e-10)
        row = dict(audit=v,market={},measurement={},physical={},deletion={},accounting={})
        a = dict(id=539,sha256_lf={},intervals={},groups={f'i{i}_{m}_{d}':row for i,m,d in r.CASES})
        with patch.object(r,'check_hashes'):
            r.portable(a)
            v['branches'] -= 1
            with self.assertRaises(ValueError):
                r.portable(a)
            v['branches'] += 1
            v['max_raw'] = 1e-5
            with self.assertRaises(ValueError):
                r.portable(a)
            v['max_raw'] = 0
            a['groups'].popitem()
            with self.assertRaises(ValueError):
                r.portable(a)

    def test_receipt(self):
        tag = dict(edition='B',ix=1,mode='near',denom='ratio')
        a = dict(passed=True,key={'amount':0.5})
        b = dict(passed=True,denom='ratio',cover=0.5,limit=1e-12,stock={'end_stock':1.,'denominator':2.})
        a['scores'] = dict(raw=0.,ratio=0.,scaled=0.,root=1e-12,limit=1e-12)
        def run():
            r.crosscheck(dict(passed=True),a,b,dict(tag=tag,review=b),1,'near','ratio',0.001)
        run()
        b['stock']['end_stock'] = 1.+1e-10
        gap = b['stock']['end_stock']-1.
        a['scores'].update(raw=gap,ratio=gap/2,scaled=gap/0.001,limit=gap/0.001)
        with self.assertRaises(ValueError):
            run()
        a['passed'] = False
        with self.assertRaises(ValueError):
            run()
        tag['edition'] = 'A'
        with self.assertRaises(ValueError):
            r.crosscheck(dict(passed=False),a,None,dict(tag=tag,review=None),1,'near','ratio',0.001)
