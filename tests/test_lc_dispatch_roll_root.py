"""#618. Synthetic root decisions only, without reading solved trees."""
from contextlib import contextmanager
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_roll_root as audit
from tests.test_lc_dispatch_integration import synthetic


sc = audit.screen


@contextmanager
def case(arm='both', depth=5):
    t, _, v = synthetic(1)
    t.ix, t.id, t.mode = 1, 6, 'free'
    m = t.m
    line = m.base_model
    line.now, line.later, line.end = 1., 0., 0.
    line.p = replace(line.p, shock_scales=tuple(line.primitive))
    key = dict(cover=.2, sign=7, ratio=1.02, delta=[.001, -.001])

    def synthetic_opening(t, cover, sign):
        # The real independent check also verifies the #441 scale certificates.
        x = t.center.copy()
        x[:4] = m.eps[sign]*m.p.shock_scales
        x[[5, 19]] = m.c0.commitment
        x[18] = cover*m.c0.q - m.e*m.c0.commitment/m.loss
        return x

    with sc.model.installed(t, arm), patch.object(sc.signed, '_opening', synthetic_opening):
        t.s = sc.model.opening(m, sc.old.root(t, key['cover'], key['sign'], key['ratio'], key['delta']))
        x = t.s[None].copy()
        child = t.move(x, t.allocation(x, v)).reshape(8, 27)
        u = np.repeat(v, 8, axis=0)
        u[:, 4] = np.linspace(-.01, .02, 8)
        # Inaccessible suffixes expose attempts to audit the child trees twice.
        suffix = [None]*(depth-1)
        yield t, [x, child, *suffix], [v, u, *suffix], key


class FrozenRoot(unittest.TestCase):
    def test_both_signs_and_full_signed_rows_against_the_original_solver(self):
        for arm, depth in (('identity', 4), ('both', 5)):
            with self.subTest(arm=arm), case(arm, depth) as (t, x, v, key):
                saved = t.s
                with patch.object(sc, 'parent', wraps=sc.parent) as parent:
                    checks = audit.roots(t, x, v, key)
                self.assertIs(t.s, saved)
                self.assertEqual([r['sign'] for r in checks], [7, 6])
                self.assertEqual(parent.call_count, 2)
                for record, call in zip(checks, parent.call_args_list, strict=True):
                    state = call.args[1]
                    self.assertEqual(np.sign(state[0, 3]), 1 if record['sign'] == 7 else -1)
                    self.assertFalse(call.args[-1])
                    self.assertFalse(record['passed'])  # Off-equilibrium choices are intentional.
                    for scaled, label in ((False, 'raw'), (True, 'scaled')):
                        expected = t.residual(state, v[0], v[1], scaled)[0]
                        rows = record[label+'_rows']
                        self.assertEqual(len(rows), 32)
                        self.assertTrue(all(type(a) is float for a in rows))
                        assert_allclose(rows, expected, rtol=0., atol=1.e-13)
                        self.assertAlmostEqual(max(map(abs, rows)), record['maxima'][label])
                        self.assertIn(label, record['failed'])
                    self.assertLessEqual(record['maxima']['transition'], audit.STATE)
                json.dumps(checks, allow_nan=False)

    def test_only_the_negative_sign_fails_the_synthetic_clear_control(self):
        # Isolate the Boolean gates from the off-equilibrium economic fixture.
        with case() as (t, x, v, key):
            original = sc.accounts.controls
            def controls(*args):
                z = original(*args)[0]
                return z, {'ledger': 0.}, {'strict': 1.}

            def parent(tree, state, *_):
                errors = dict(raw=0., scaled=0., fold_raw=0., fold_scaled=0.)
                return errors, {'collateral': float(np.sign(state[0, 3]))}

            with patch.object(sc.accounts, 'controls', controls), patch.object(sc, 'parent', parent), \
                    patch.object(t, 'equations', return_value=np.zeros((1, 32))):
                high, low = audit.roots(t, x, v, key)
            self.assertTrue(high['passed'])
            self.assertFalse(low['passed'])
            self.assertEqual(low['bad'], {'collateral': -1.})

    def test_peak_mismatch_cannot_be_accepted_and_restores_state(self):
        with case() as (t, x, v, key):
            saved = t.s
            parent = sc.parent
            def wrong(*args):
                errors, room = parent(*args)
                errors['scaled'] += .1
                return errors, room
            with patch.object(sc, 'parent', wrong), self.assertRaisesRegex(ValueError, 'peak'):
                audit.roots(t, x, v, key)
            self.assertIs(t.s, saved)

    def test_saved_state_changes_and_unsupported_entries_are_rejected(self):
        with case() as (t, x, v, key):
            saved = t.s
            for bad in (6, True, 17):
                with self.assertRaises(ValueError):
                    audit.roots(t, x, v, dict(key, sign=bad))
            with self.assertRaises(ValueError):
                audit.roots(t, x[:2], v[:2], key)
            x[1][2, 3] += 1.e-5
            with self.assertRaises(AssertionError):
                audit.roots(t, x, v, key)
            self.assertIs(t.s, saved)
            v[1][0, 5] = np.nan
            with self.assertRaises(ValueError):
                audit.roots(t, x, v, key)
        with case('flex') as args, self.assertRaises(ValueError):
            audit.roots(*args)
