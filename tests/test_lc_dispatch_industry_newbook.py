"""Synthetic audits against the existing #819 and #828 portable fixtures."""
import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_industry_newbook as src
from tests.test_lc_dispatch_v2_book_rows import Toy


class TestNewBook(unittest.TestCase):
    def test_repricing_matches_original_books_at_both_depths(self):
        for side in (-1,1):
            t = Toy(side)
            book,_ = src.book.extract(t,t.X,t.V,2)
            archived = np.column_stack([book[k] for k in src.book.BOOK])
            thirds = src.third.evaluate(t,t.X,t.V,archived)
            for j in (1,2):
                out = src.audit(t,t.X,t.V,j)
                json.dumps(out,allow_nan=False)
                self.assertTrue(out['passed'])
                self.assertEqual(out['collateral_sign'],side)
                self.assertEqual(np.asarray(out['repricing']).shape,(8**j,2))
                self.assertTrue(all(out['supported']))
                opening = slice(0,1) if j==1 else slice(1,9)
                following = slice(1,9) if j==1 else slice(9,73)
                for key in ('F','H','P'):
                    np.testing.assert_allclose(out['opening'][key],book[key][opening],atol=src.EPS,rtol=0.)
                    np.testing.assert_allclose(out['exit'][key],book[key][following],atol=src.EPS,rtol=0.)
                np.testing.assert_allclose(out['opening']['J'],thirds['J'][opening],atol=src.EPS,rtol=0.)
                shape = np.diff(out['repricing'],axis=1)[:,0]
                np.testing.assert_allclose(shape,thirds['u'][opening].ravel(),atol=src.EPS,rtol=0.)
                state = out['layers']['opening_three']
                self.assertLess(max(state['max_error'].values()),src.EPS)

    def test_third_only_failure_stays_in_failed_parent_block(self):
        t = Toy()
        F3 = np.exp(t.V[3][:,5])
        F3[:64] += np.repeat(.6*t.X[2][:8,0],8)
        t.V[3][:,5] = np.log(F3)
        out = src.audit(t,t.X,t.V,2)
        a = out['layers']
        self.assertFalse(out['passed'])
        self.assertTrue(a['opening_two']['passed'] and a['exit_two']['passed'])
        self.assertEqual(a['opening_three']['status'],['unsupported']+['supported']*7)
        self.assertEqual(out['supported'],[False]*8+[True]*56)
        np.testing.assert_allclose(a['opening_three']['gain'][0], [.08,.08,0.],atol=1.e-12)

    def test_one_failed_exit_qualifies_no_sibling_under_its_parent(self):
        t = Toy(slope=2.)
        out = src.audit(t,t.X,t.V,2)
        self.assertTrue(out['layers']['opening_two']['passed'])
        self.assertFalse(out['layers']['exit_two']['passed'])
        self.assertEqual(out['layers']['opening_three']['old_out'],[True]*8)
        self.assertFalse(any(out['supported']))
        # Exit layer 2 must not impose a gate on the different j=1 comparison.
        self.assertTrue(src.audit(t,t.X,t.V,1)['passed'])

    def test_collateral_failure_is_reported_without_pricing_qualification(self):
        t = Toy()
        t.s[11:14]=[0.,6.,6.]
        t.X[0][0]=t.s
        for d in range(3):
            state = t.X[d]
            t.X[d+1] = t.successors(state,t.allocation(state,t.V[d]))[:,1::2].reshape(-1,27)
        out = src.audit(t,t.X,t.V,1)
        self.assertEqual(out['layers']['opening_two']['eligible_F'],[True])
        self.assertEqual(out['layers']['opening_two']['status'],['unpriced'])
        self.assertLess(out['layers']['opening_two']['min_collateral'],0.)
        self.assertEqual(len(out['repricing']),8)
        self.assertFalse(any(out['supported']))

    def test_unsupported_financial_boundary_and_no_terminal_quote(self):
        t = Toy()
        before = src.audit(t,t.X,t.V,2)
        t.V[4][:,5] = 50.
        self.assertEqual(src.audit(t,t.X,t.V,2),before)
        t.V[0][:,24:26]=[-t.volume,0.]
        for d in range(3):
            state=t.X[d]
            t.X[d+1]=t.successors(state,t.allocation(state,t.V[d]))[:,1::2].reshape(-1,27)
        out = src.audit(t,t.X,t.V,1)
        self.assertFalse(out['layers']['opening_two']['eligible_F'][0])
        self.assertEqual(out['layers']['opening_two']['status'],['unpriced'])
        self.assertFalse(out['passed'])
        with self.assertRaises(ValueError):
            src.audit(t,t.X,t.V,3)

    def test_supported_interior_owner_need_not_hold_zero(self):
        t = Toy()
        for d in range(4):
            x,v = t.X[d],t.V[d]
            v[:,4] = np.log(x[:,16])
            v[:,5] = np.log(2.+.1*d)
            v[:,24:26] = [-.15,.10]
            t.X[d+1] = t.successors(x,t.allocation(x,v))[:,1::2].reshape(-1,27)
        out = src.audit(t,t.X,t.V,2)
        self.assertTrue(out['passed'])
        self.assertTrue(all(out['supported']))
        self.assertAlmostEqual(t.allocation(t.X[1],t.V[1])['h'][0,2],.05)


if __name__ == '__main__':
    unittest.main()
