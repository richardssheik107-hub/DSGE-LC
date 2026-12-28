"""Synthetic signed trees only. No release files are opened."""
from contextlib import ExitStack
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_spread_archive as archive


class SpreadArchive(TestCase):
    def setUp(self):
        f, t, a = archive.forward, archive.titles, archive.advance
        stack = ExitStack()
        self.addCleanup(stack.close)
        def mock(obj, name, **kwargs):
            return stack.enter_context(patch.object(obj, name, **kwargs))

        days = ('2025-02', '2025-04')
        mock(t, 'DAYS', new=days)
        self.expected = {arm: [] for arm in t.ARMS}
        self.market = {arm: [] for arm in t.ARMS}
        self.sealed = {arm: [] for arm in t.ARMS}
        self.records, self.stream = {}, []
        s, r = {}, {}
        for j, day in enumerate(days, 1):
            for k in range(8):
                addr = (day, k)
                self.stream.append((day, k, j, addr, 'x', 'v', 'prob', ('X', 'V')))
                s[addr] = (addr, None, {'sha': 'S'}, None)
                r[addr] = (addr, None, {'sha': 'A0'}, None)
                self.records[addr] = {}
            n = 8**(j+1)
            for index, arm in enumerate(t.ARMS):
                address = np.arange(n)
                prev = 5.+address//8+index//2
                h = .01*j+.001*(address//8)+.02*(index//2)
                e = .02*index+.0001*address
                g = -.12*j+.0002*address
                active = (address % 2 == 0) & (arm in ('S', 'A'))
                data = dict(prev_q=prev, q=prev*np.exp(h+e), current_plan=prev*np.exp(h),
                            next_plan=prev*np.exp(h+e+g), delay=.1*active)
                for k in range(8):
                    self.records[day, k][arm] = {key: np.split(v, 8)[k] for key, v in data.items()}
                market = np.zeros((n, 4))
                market[:, 1] = h+e
                sealed = np.zeros((n, len(f.intent.NAMES)))
                sealed[:, 4:8] = np.column_stack((h, e/2, e/3, e/6))
                sealed[:, -1] = active
                self.market[arm].append(market)
                self.sealed[arm].append(sealed)
                self.expected[arm].append(np.column_stack((e, e+g, g)))

        def extract(addr, x, v, j, prob, X, V, U, W, Z, Y):
            self.assertEqual((x, v, prob, X, V), ('x', 'v', 'prob', 'X', 'V'))
            self.assertEqual((U, W, Z, Y), ((addr, 'S'), 4-j, (addr, 'A0'), j))
            return self.records[addr]

        mock(f.intent, 'load', return_value=self.sealed)
        mock(t, 'inputs', return_value=(self.market, None))
        mock(a, 'complete', side_effect=lambda mod, root: r if mod is t.revoke.release else {})
        mock(t.joint.release, 'review', return_value=s)
        mock(a.release, 'stream', side_effect=lambda *args: iter(self.stream))
        for loader in (t.joint.solve, t.revoke.release.solve):
            mock(loader, 'load', side_effect=lambda path, sha, depth: ((path, sha), depth))
        mock(f.orders, 'extract', side_effect=extract)

    def test_retains_native_addresses_across_a_calendar_gap(self):
        result = archive.gather(None, None)
        self.assertEqual(tuple(result), ('D', 'S', 'A', 'A0'))
        for arm, seq in result.items():
            self.assertEqual([v.shape for v in seq], [(64, 3), (512, 3)])
            for actual, expected in zip(seq, self.expected[arm], strict=True):
                np.testing.assert_allclose(actual, expected, atol=1.e-13, rtol=0.)

    def test_detects_misaligned_signed_rows_before_averaging(self):
        for source, col in ((self.sealed, 4), (self.sealed, 6), (self.sealed, -1), (self.market, 1)):
            column = source['S'][1][:, col]
            old = column.copy()
            column[:] = np.roll(column, 1)
            with self.subTest(col=col), self.assertRaises(AssertionError):
                archive.gather(None, None)
            column[:] = old

    def test_malformed_openings_rejected(self):
        original = self.stream.copy()
        for stream in (original[:-1], original+[original[0]], original[::-1]):
            self.stream[:] = stream
            with self.assertRaises(ValueError):
                archive.gather(None, None)
        self.stream[:] = original
        self.records['2025-04', 7]['A']['next_plan'] = np.ones(63)
        with self.assertRaises(ValueError):
            archive.gather(None, None)
