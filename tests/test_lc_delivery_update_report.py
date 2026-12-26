import unittest
from unittest.mock import patch
import numpy as np
from scripts.lc_evidence import delivery_update_report as report

u = report.src


class Update(unittest.TestCase):
    def test_one_revision(self):
        a = np.arange(27.*8).reshape(8,27)+2.
        backup = a.copy()
        b,c = [u.roots(a,1.025,f) for f in (1.,.5)]
        np.testing.assert_array_equal(a,backup)
        np.testing.assert_array_equal(np.delete(a,17,1),np.delete(b,17,1))
        np.testing.assert_array_equal(b[:,17],a[:,4]*1.025)
        np.testing.assert_array_equal(c[:,17],.5*(b[:,17]+a[:,17]))
        for v in (0.,-1.,np.nan,np.inf):
            with self.assertRaises(ValueError):
                u.roots(a,v,1.)

    def test_coverage(self):
        a = report.full({'test':{j:j+1 for j in range(8)},'lost':{j:j for j in range(1,8)}})
        self.assertEqual(a,{'test':list(range(1,9)),'lost':None})

    def test_denominators(self):
        single = dict(initial=0.,raw=1e-12,scaled=1e-13,branches=9344,
                      full_branches=139776,opening_histories=32)
        late = dict(single,branches=9216,full_branches=139264,opening_histories=512)
        audit = report.numerical([single]*168+[late]*8,176,0)
        self.assertEqual(audit['opening_histories'],9472)
        self.assertEqual(audit['full_branches'],24596480)
        row = dict(audit=audit,market=dict(common_months=22),
                   inventory=dict(expected=22,covered=22,missing=0,diagnostics={}),
                   parent=dict(months=22,complete=22,missing=0,suppressed=0,parents=232,pairs=176,
                               **{side:{k:dict(parents=0) for k in report.prior.LABELS}
                                  for side in report.prior.MODES}))
        obj = dict(id=556,sha256_lf={},groups={f'i{i}_{m}':row for i,m in u.old.h.r.keys()})
        with patch.object(report,'check_hashes'), patch.object(report,'coverage'):
            report.portable(obj)
            for k in ('opening_histories','full_branches','branches','accepted'):
                audit[k] -= 1
                with self.assertRaises(ValueError):
                    report.portable(obj)
                audit[k] += 1
