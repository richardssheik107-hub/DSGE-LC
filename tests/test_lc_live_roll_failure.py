"""Portable #412 checks. No private trees are loaded."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import live_roll_failure as a


class RollFailure(unittest.TestCase):
    def test_old_positions_pay_and_clear(self):
        x = np.zeros((2, 27))
        x[:, 14:17] = [-2., 3., 1.]
        signed, pay = a.settlement(x, np.array([.5, 1.25]))
        np.testing.assert_array_equal(signed[0], [0., -2., 3., -1.])
        np.testing.assert_array_equal(pay[0], [0., 1., -1.5, .5])
        np.testing.assert_array_equal(pay[1], [0., -.5, .75, -.25])
        np.testing.assert_array_equal(pay.sum(1), 0.)

    def test_invoice_custody_and_no_current_mark(self):
        m = SimpleNamespace(e=.5, late=.2, p=SimpleNamespace(inventory_survival=.5, storage_linear=.2, al=1.))
        x = np.zeros((1, 27))
        x[0, 5] = x[0, 19] = 2.
        x[0, 11:17] = [0., -1., -2., 1., -1., 2.]
        z = {k: np.zeros(1) for k in ('cq','cj','adjustment','extra','storage','nd','q','w','nw','ac')}
        z.update(consumption=np.ones((1, 4)), c=np.array([2.]), ds=np.array([1.]), spot=np.array([3.]),
                 point_price=np.array([3.]), advance_price=np.array([3.2]),
                 pb=np.array([2.]), yb=np.array([6.]), bond_price=np.array([.5]))
        old, _, pay, net, b = a.payments(m, x, z)
        np.testing.assert_allclose(old, [[0.,-1.,-2.,3.]])
        np.testing.assert_allclose(net, [[-1.,11.,-1.4,-1.]])
        np.testing.assert_allclose(pay, [[0.,1.,-1.,0.]])
        np.testing.assert_allclose(b, [[-2.,22.,-8.8,4.]])

    def test_face_not_market_value_and_accumulated_loss(self):
        # Prior loss has already reduced the entering bond to -0.2.
        gap, once, full, moved = a.breakdown(np.array([-.2]), np.array([-.1]), np.array([.5]),
                                            np.array([-.05]), np.array([-.7]), -.5, np.array([-.2]))
        np.testing.assert_allclose([gap, once, full, moved], [[-.2], [-.1], [.3], [-.5]])
        with self.assertRaises(ValueError):
            a.breakdown(np.array([1.]), np.array([0.]), np.array([.5]), np.array([0.]),
                        np.array([1.]), -.5, np.array([0.]))

    def test_stop_and_role_overlap(self):
        visits = []
        def fake(prefix, optional):
            visits.append(prefix)
            return False if prefix == '12' else (None if prefix == '7' and optional else True)
        tags, paths, pending = a.walk({'modal': [[1,2,3], [3,1,4]]}, fake, True)
        self.assertEqual([p['completed'] for p in paths], [0,1])
        self.assertEqual(paths[0]['final'], '12')
        self.assertNotIn('123', visits)
        self.assertEqual((tags['1'], tags['3'], tags['6'], pending), ('path','overlap','sibling',1))
        self.assertNotIn('7', tags)

    def test_early_failure_and_seed_deduplication(self):
        status = [('dynamic', 2, 'debt_D', 2), ('leaf', 3, 'debt_D', 4)]
        failing = dict(prefix='4', accepted=0, exception=0, numeric=0, economic=1, status=status, details=[])
        exception = dict(prefix='5', accepted=0, exception=1, numeric=0, economic=0, status=[], details=[])
        ok = dict(exception, accepted=1, exception=0)
        nodes = {'4': [failing, deepcopy(failing)], '5': [exception, ok]}
        tags = {'4':'path','5':'sibling'}
        all_tries = a.aggregate(nodes, tags, 'all_tries')
        unique = a.aggregate(nodes, tags, 'all')
        self.assertEqual((all_tries['failed'], unique['failed']), (3,1))
        self.assertEqual(all_tries['types']['exception'], 1)
        self.assertEqual(unique['constraints'], {'debt_D': 1})
        self.assertEqual(unique['layers'], {'2':1, '3':1})
        self.assertEqual(unique['first_layer'], {'2':1})
        self.assertEqual(unique['terminal_only'], 0)
        self.assertEqual([a.layer_name(j, 3) for j in range(4)], ['root','dynamic','dynamic','leaf'])

    def test_compare_identical_queries(self):
        comp = a.compare({'3':True,'4':False,'33':False}, {'3':True,'4':True,'44':True})
        self.assertEqual(comp['common'], 2)
        self.assertEqual(comp['both_ok'], 1)
        self.assertEqual(comp['near_only_ok'], 1)

    def test_forbid_incomplete_release(self):
        with self.assertRaises(ValueError):
            a.validate(dict(pilot=True, cases=[]))
        with self.assertRaises(ValueError):
            a.validate(dict(pilot=False, cases=[dict(index=0),dict(index=1)]))

    @unittest.skipUnless(a.OUT.exists(), 'Full #412 publication not yet available')
    def test_public_provenance(self):
        obj = a.validate(a.read(a.OUT))
        obj['cases'][0]['counts']['unique'] += 1
        with self.assertRaises(ValueError):
            a.validate(obj)


if __name__ == '__main__':
    unittest.main()
