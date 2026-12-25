import copy
import unittest
from scripts.lc_evidence import live_tree_report as tree


class TreeEvidence(unittest.TestCase):
    def test_exact_paths(self):
        record = tree.validate(tree.read(tree.OUT))
        lines = [v for r in record['summary'] for v in r['attempts']]
        self.assertEqual((len(lines),sum(int(v['passed']) for v in lines)),(53,41))
        example = next(x['attempts'][-1] for x in record['summary']
                       if (x['case'],x['closure'])==(16,'worker'))
        self.assertLess(example['raw'],1.e-8)
        self.assertEqual(example['infeasible'],[0,0,0,16])
        self.assertFalse(example['passed'])
        self.assertGreater(example['expanded'],0)

    def test_no_postselection(self):
        x = copy.deepcopy(tree.read(tree.OUT))
        x['summary'][-1]['attempts'][-1]['passed'] = True
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            tree.validate(x)
