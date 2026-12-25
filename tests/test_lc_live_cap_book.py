"""Static unit checks plus an optional offline replay of the #371/#372 checkpoints."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import live_cap_book as book, live_tree_run as old
from scripts.lc_evidence import live_buffer, live_cap, live_cap_run
from scripts.lc_evidence.record import require


def anchor(extra, count=1):
    """Steady physical controls, with and without the downstream stock."""
    m = live_buffer.Buffer(0, 'primary', 1) if extra else live_buffer.supply.Local(0).core
    if extra:
        m.base = m.base.core
    x = np.tile(m.center, (count, 1))
    y = np.tile(m.positive_anchor, (count, 1))
    z = m.recover(x, y, np.zeros((count, 3)))
    return SimpleNamespace(m=m, extra=extra), x, z


class CapacityBooks(unittest.TestCase):
    def test_six_absolute_pairs(self):
        s = np.array([[0., 0., 3., -1.e-4, 0., 5.]])
        w = np.array([[2., 0., 0., 0., -1.e-3, .25]])
        e = book.complementarity(s, w)
        self.assertEqual(len(e), 24)
        for name in book.COLUMNS[:3]:
            self.assertTrue(all(v[0] == 0. for k, v in e.items() if k.endswith(name)))
        self.assertEqual(e['primal_negative_toll_sc'][0], -1.e-4)
        self.assertEqual(e['dual_negative_toll_mica'][0], -1.e-3)
        self.assertEqual(e['min_toll_salt'][0], .25)
        self.assertEqual(e['product_toll_salt'][0], 1.25)

    def test_nested_center_and_shape(self):
        for extra in (False, True):
            tree, x, z = anchor(extra, 2)
            prev = old.books(tree, x, z)
            z['mult'] = np.zeros((len(x), 6))
            d = book.detail(tree, x, z)
            acc, floor, pay = book.books(tree, x, z)
            self.assertIsNone(book.first(d))
            self.assertTrue(all(v.shape == (2,) for v in (acc, floor, pay)))
            np.testing.assert_allclose(acc, prev[0], atol=1.e-13, rtol=0.)
            np.testing.assert_allclose(np.minimum(floor, d['slack'].min(1)), prev[1],
                                       atol=1.e-13, rtol=0.)
            np.testing.assert_array_equal(pay, prev[2])
            with self.assertRaises(ValueError):
                book.detail(tree, x, dict(z, mult=np.zeros((len(x), 5))))

    def test_transfer_and_physical_costs(self):
        # Off-equilibrium controls: toll scarcity changes the invoice, a uniform
        # own wedge leaves tonnage unchanged. Only uneven redispatch uses resources.
        for extra in (False, True):
            tree, x, z = anchor(extra, 4)
            m = tree.m.base if extra else tree.m
            dual = np.zeros((4, 6))
            dual[1, 0] = .01
            dual[2, 4] = .02
            dual[3, :3] = .01
            z = live_cap.dispatch(m, z, dual)
            d = book.detail(tree, x, z)
            first = book.first(d)
            self.assertEqual(first['row'], 1)
            self.assertIn('product_own_sc', first['errors'])
            self.assertAlmostEqual(z['fee'][2]-z['fee'][0], .02*m.mix[1])
            self.assertAlmostEqual(z['fee'][3]-z['fee'][0], -.01)
            self.assertGreater(z['cq'][1], z['cq'][0])
            for i in (2, 3):
                self.assertAlmostEqual(z['cq'][i], z['cq'][0])
            charge = z['raw_cost']+z['raw_dispatch']
            np.testing.assert_allclose(d['errors']['E38.final_resources_redundant_audit'],
                                       -charge, rtol=0., atol=1.e-13)
            np.testing.assert_allclose(d['errors']['E33.budget_F'], charge, rtol=0., atol=1.e-13)
            for k, v in d['errors'].items():
                if k.startswith(('min_', 'product_', 'E38.', 'E33.budget_F')):
                    continue
                self.assertLess(abs(v).max(), 1.e-13, k)

    def test_misstatements_are_named(self):
        tree, x, z = anchor(True, 3)
        z = live_cap.dispatch(tree.m.base, z, np.zeros((3, 6)))
        for key in ('entry_mica', 'raw_raise', 'raw_dispatch', 'fee', 'handling', 'carry_price'):
            z[key][1] += .001
        z['raw_end'][1, 0] += .002
        z['space'][1, 5] += .003
        z['planned'][1] = 0.
        z['mult'][2, 3] = -.01
        found = book.first(book.detail(tree, x, z))
        self.assertEqual(found['row'], 1)
        self.assertEqual(found['margins'], {'planned': 0.})
        for field in ('entry_mica', 'ledger_raw_raise', 'ledger_raw_dispatch', 'ledger_fee',
                      'ledger_handling', 'ledger_carry_price', 'reserve_sc', 'space_toll_salt'):
            self.assertIn(field, found['errors'])
        self.assertNotIn('dual_negative_toll_sc', found['errors'])


def local(run, live):
    """Reproduce known overloads, then independently check all active c016/d3 cells."""
    for key, depth in ((1, 4), (16, 3)):
        folder = Path(f'c{key:03}/worker/d{depth}')
        t = old.tr.Tree(run, live/'双标尺A', 5, key, 'worker')
        meta, decisions = old.load(t, live/'条件树A'/folder, depth)
        counts = []
        for j, (x, v) in enumerate(zip(t.state(decisions), decisions, strict=True)):
            z = t.allocation(x, v)
            prev = old.books(t, x, z)
            d = book.detail(t, x, dict(z, mult=np.zeros((len(x), 6))))
            slack = d['slack'].min(1)
            np.testing.assert_allclose(np.minimum(d['floor'], slack), prev[1], atol=1.e-13, rtol=0.)
            np.testing.assert_allclose(d['acc'], np.maximum(prev[0], -slack), atol=1.e-13, rtol=0.)
            np.testing.assert_array_equal(d['settle'], prev[2])
            failed = (d['acc'] > 1.e-8) | (d['floor'] <= 0.) | (d['settle'] > 1.e-12)
            counts.append(int(failed.sum()))
            first = book.first(d)
            require(counts[-1] == meta['levels'][j]['bad'] and
                    (first['row'] if first else None) == meta['levels'][j]['first'],
                    'Original failure locations')
        require(counts[-1] > 0 and not any(counts[:-1]), 'Leaf overload in the old control')
        print('371', key, counts)

    t = live_cap.Cap(run, live/'双标尺A', 5, 16, 'worker')
    meta, states, decisions = live_cap_run.load(t, live/'上限树A/c016/worker/d3', 3, full=True)
    require(meta['solved'], 'Qualified capacity example')
    rebuilt = t.state(decisions)
    nodes = 0
    for j, (x, v) in enumerate(zip(states, decisions, strict=True)):
        np.testing.assert_allclose(x, rebuilt[j], atol=1.e-13, rtol=0.)
        z = t.allocation(x, v)
        d = book.detail(t, x, z)
        require(book.first(d) is None, 'Capacity ledger, strict margins or settlement')
        hit = d['dual'] > 1.e-8
        require(hit.sum(0).tolist() == meta['levels'][j]['active'], 'Active columns')
        nodes += int(hit.any(1).sum())
        print('372', j, len(x), hit.sum(0).tolist(), d['acc'].max(), d['floor'].min(), d['settle'].max())
    require(nodes > 0, 'Multiplier check must include a binding node')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--local', type=Path, nargs=2)
    args, rest = cli.parse_known_args()
    if args.local:
        local(*args.local)
    else:
        unittest.main(argv=[__file__, *rest])
