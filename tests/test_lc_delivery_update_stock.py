"""Synthetic accounting controls for #555. No signed archives or market data."""
from copy import deepcopy
from itertools import product
import json
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import delivery_update_stock as s


class Tree:
    ns, nu, ix, mode = 27, 32, 1, 'free'
    prob = np.full(8, .125)
    m = SimpleNamespace(e=.45, loss=.9, tau=.25, late=.5, c0=SimpleNamespace(q=2.),
                        p=SimpleNamespace(inventory_survival=.9, shock_scales=np.ones(4)),
                        eps=np.array(list(product((-1., 1.), repeat=4))))

    def allocation(self, x, v):
        q, free, c, plan = v[:, :4].T
        due = x[:, 19]
        nxt = (x[:, 5]+c)/2
        held = .5*nxt
        physical = free+held
        delivery = q+.9*(x[:, 18]+.5*due)-physical
        return dict(q=q, inv=free, c=c, planned=plan, due=due, due_next=nxt,
                    ds=delivery-due, physical_delivery=delivery, physical=physical,
                    client=.25*held, earmarked=.75*held)

    def move(self, x, z):
        child = x.copy()
        for i, k in ((4, 'q'), (5, 'c'), (17, 'planned'), (18, 'inv'), (19, 'due_next')):
            child[:, i] = z[k]
        return np.repeat(child, 8, axis=0)


def fixture(j=1, rep=0):
    t = Tree()
    root = np.zeros((1, 27))
    root[0, :4] = t.m.eps[2*rep+1]
    root[0, [4, 5, 17, 18, 19]] = (2., .5, 2., .75, .5)
    v = [np.zeros((8**k, 32)) for k in range(5)]
    for a in v:
        a[:, :4] = (2., .75, .5, 2.)
    v[j][:, 1] = .85
    def states(start, controls):
        rows = [start]
        for a in controls[:-1]:
            rows.append(t.move(rows[-1], t.allocation(rows[-1], a)))
        return rows
    x = states(root, v)
    y = x[j].copy()
    y[:, 17] = 1.1*y[:, 4]
    V = [a.copy() for a in v[j:]]
    V[0][:, :3] = (2.2, 0., .7)
    X = states(y, V)
    return t, x, v, X, V, j, 1.1


def calendar():
    layers = {j: [s.inspect(*fixture(j, k)) for k in range(8)] for j in (1, 2)}
    return {d:deepcopy(layers[2 if d == s.storage.DELAYED else 1]) for d in s.DATES}


class TestStock(unittest.TestCase):
    def test_signed_flows_and_reservations(self):
        for j in (1, 2):
            r = s.inspect(*fixture(j))
            a, b, c = (r['means'][key] for key in ('old', 'new', 'change'))
            self.assertAlmostEqual(a['physical'], .05)
            self.assertAlmostEqual(b['physical'], -.35)
            self.assertAlmostEqual(b['loss'], .05)
            self.assertAlmostEqual(c['output'], .1)
            self.assertAlmostEqual(c['delivery'], .5)
            self.assertAlmostEqual(c['ds'], .5)
            self.assertAlmostEqual(c['due'], 0.)
            self.assertAlmostEqual(c['due_next'], .05)
            self.assertAlmostEqual(c['protected'], .025)
            self.assertAlmostEqual(c['flexible'], -.425)
            self.assertEqual(r['corners'], dict(old=0, new=8**j, entered=8**j, left=0))

    def test_full_offsets_corners_flips_and_counts_only(self):
        records = calendar()
        out = s.summary(json.loads(json.dumps(records, allow_nan=False)))
        a = out['diagnostics']
        self.assertEqual(a['output_up'], 22)
        self.assertEqual(a['fully_offset'], 22)
        self.assertEqual(a['partly_offset'], 0)
        self.assertEqual(a['old']['physical']['up'], 22)
        self.assertEqual(a['new']['physical']['down'], 22)
        self.assertEqual(a['change']['due']['flat'], 22)
        self.assertEqual(a['flips']['log_physical']['up_to_down'], 22)
        self.assertEqual(a['corners']['entered'], 22)
        def check(obj):
            if isinstance(obj, dict):
                for k, z in obj.items():
                    self.assertNotIn(k, records)
                    check(z)
            else:
                self.assertIs(type(obj), int)
                self.assertTrue(0 <= obj <= 22)
        check(out)

    def test_partial_offsets_and_log_vs_level(self):
        rows = calendar()
        d = s.storage.DELAYED
        for k in range(8):
            args = fixture(2, k)
            t, _, _, X, V, *_ = args
            # New stocks .3 or 2.1 average 1.2 but have geometric mean below one.
            V[0][::2, 1] = 1.8
            X[1] = t.move(X[0], t.allocation(X[0], V[0]))
            rows[d][k] = s.inspect(*args)
        a = s.summary(rows)['diagnostics']
        self.assertEqual(a['partly_offset'], 1)
        self.assertEqual(a['fully_offset'], 21)
        self.assertEqual(a['new']['physical']['up'], 1)
        self.assertEqual(a['new']['log_physical']['up'], 0)

    def test_incomplete_window_or_duplicate_pairs(self):
        records = calendar()
        d = s.storage.DELAYED
        records[d] = None
        self.assertEqual(s.summary(records), dict(expected=22, covered=21, missing=1, diagnostics=None))
        del records[d]
        with self.assertRaises(ValueError):
            s.summary(records)
        records[d] = [s.inspect(*fixture(2))]*8
        with self.assertRaises(ValueError):
            s.summary(records)

    def test_same_parent_and_revised_plan_only(self):
        for index in (4, 17, 18, 19, 23):
            args = fixture()
            args[3][0][0, index] += .01
            with self.assertRaises(ValueError):
                s.inspect(*args)
        args = fixture()
        args[1][0][0, 3] = -1.
        with self.assertRaises(ValueError):
            s.inspect(*args)

    def test_clock_rule_and_reconciliation_are_not_interchangeable(self):
        records = calendar()
        d = s.storage.DELAYED
        bad = records[d][0]
        for field, replacement in (('layer', 1), ('ix', 3), ('ratio', .5)):
            initial = bad[field]
            bad[field] = replacement
            with self.assertRaises(ValueError):
                s.summary(records)
            bad[field] = initial
        bad['means']['change']['ds'] += .2
        with self.assertRaisesRegex(ValueError, 'reconcile'):
            s.summary(records)

    def test_flow_errors_do_not_cancel_over_children(self):
        args = fixture()
        t = args[0]
        original = t.allocation
        def wrong(x, v):
            z = original(x, v)
            if x is args[3][0]:
                for k in ('physical_delivery', 'ds'):
                    z[k][:2] += [.03, -.03]
            return z
        t.allocation = wrong
        with self.assertRaisesRegex(ValueError, 'spoilage'):
            s.inspect(*args)
