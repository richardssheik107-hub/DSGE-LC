import unittest
from scripts.lc_evidence import delivery_worker_report as r


class WorkerReport(unittest.TestCase):
    def test_mixed(self):
        a = dict(sign=3,limit=0.,preserved=True)
        q = dict(branches=9360,raw=1e-12,scaled=1e-11,initial=1e-15,worker_dynamic_error=1e-15,
                 worker_leaf_error=1e-14,worker_dynamic_binding=0,worker_leaf_binding=1)
        b = dict(passed=True,checks=[dict(sign=i,passed=True,limit=1e-11,scan=q) for i in (3,2)])
        trials = [(a,b)]*170+[(dict(a,preserved=False),b)]*5+[
            (dict(sign=1,preserved=False,failure='bad'),dict(passed=False,checks=[]))]
        z = r.stats(trials)
        self.assertEqual((z['attempts'],z['retained'],z['repaired'],z['failed']),(176,170,5,1))
        self.assertEqual(z['terminal_pairs'],175)
        r.check_audit(z)
        for key in ('attempts','retained','terminal_pairs','branches','failed'):
            with self.assertRaises(ValueError):
                r.check_audit(dict(z,**{key:z[key]+1}))
        with self.assertRaises(ValueError):
            r.stats(trials[:-1])
        bad = dict(z,maximum=dict(z['maximum'],raw=1.e-5))
        with self.assertRaises(ValueError):
            r.check_audit(bad)

    def test_same_flow_labels(self):
        self.assertEqual(r.relabel({'571':1,'gap':{'571':2}}),{'575':1,'gap':{'575':2}})
        with self.assertRaises(ValueError):
            r.relabel({'575':3,'571':4})
