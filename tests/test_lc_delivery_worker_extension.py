import unittest
from unittest.mock import patch
from scripts.lc_evidence import delivery_worker_extension as ext


class Extension(unittest.TestCase):
    def test_only_capped(self):
        a = dict(preserved=False,limit=.3,trace=[dict(limit=.3)]*19)
        self.assertTrue(ext.eligible(a))
        for row in [dict(a,limit=1e-11),dict(a,preserved=True),dict(a,trace=a['trace'][:-1]),
                    dict(a,failure='no'),dict(a,limit=.5)]:
            self.assertFalse(ext.eligible(row))

    def test_whole_register(self):
        caps = dict(preserved=False,limit=.3,trace=[dict(limit=.3)]*19)
        passed = (dict(preserved=True,limit=1e-11),
                  dict(passed=True,checks=[dict(scan=dict(raw=1e-11,scaled=1e-11,initial=0.,branches=9360))]*2))
        failed = (caps,dict(passed=False))
        edge = (dict(preserved=False,limit=1e-11),dict(passed=False))
        ledger = [(passed,None)]*172+[(failed,passed),(failed,edge),(failed,failed),(edge,None)]
        a = ext.summarize(ledger)
        self.assertEqual(a['combined'],dict(accepted=173,other_checks=2,numerical=1))
        with self.assertRaises(ValueError):
            ext.summarize(ledger[:-1]+[(failed,None)])
        with patch.object(ext,'check_hashes'):
            report = dict(id=577,sha256_lf={},groups={f'i{i}_{m}':a for i,m in ext.report.RULES})
            ext.portable(report)
            a['checked_branches'] -= 1
            with self.assertRaises(ValueError):
                ext.portable(report)
