"""Synthetic continuation, signed gate and whole-window checks for #569."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_news_failures as failures


def signed(sign, *, raw=0., strict=None, net=1., debt=1.):
    failed = {'raw': raw} if raw > failures.ck.threshold('raw') else {}
    bad = {'strict': strict} if strict is not None else {}
    margins = [dict(month=j, n=8**j, net=net, min_debt=debt, gross=1., binding=0, zero=0,
                    over=int(debt < -failures.RAW), nonpositive=int(net <= 0.))
               for j in range(failures.H + 1)]
    scan = dict(branches=failures.EDGES, raw=raw, scaled=0., initial=0., failed=failed, bad=bad,
                minimum=min(bad.values(), default=1.))
    return dict(sign=sign, scan=scan, limit=raw, margins=margins,
                passed=not failed and not bad and net > 0. and debt >= -failures.RAW)


def step(label, high=None, low=None):
    high = signed(1) if high is None else high
    low = signed(0) if low is None else low
    return dict(label=label, checks=[high, low], artifact='synthetic', trace=[dict(limit=high['limit'])])


def pair(*steps, passed=False):
    return failures._pair(dict(key=dict(sign=1), passed=passed, steps=steps),
                          lambda label, check: {'net_fee', 'net_spot'})


class NewsFailureTests(unittest.TestCase):
    def test_mixed_reasons_count_once_per_attempt(self):
        a = signed(1, raw=1.e-6, strict=-.1, net=-.1)
        b = signed(0, raw=1.e-6, strict=-.1, net=-.1, debt=-.2)
        result = failures._counts([pair(step('direct', a, b), step('half', a, b))])
        self.assertEqual(result['final']['both_failed'], 1)
        for name in ('direct', 'half'):
            counts = result['stages'][name]
            self.assertEqual(counts['original_and_boundary'], 1)
            self.assertEqual(counts['raw_equations'], 1)
            self.assertEqual(counts['original_tolerance'], 1)
            self.assertEqual(counts['by_boundary'], dict(net_fee=1, net_spot=1, debt_D_floor=1))

    def test_half_passed_then_retry_failure_and_last_full_step(self):
        high_bad, low_bad = signed(1, raw=1.e-6), signed(0, raw=1.e-6)
        rows = [pair(step('direct', high_bad), step('half'), dict(label='retry', failure='LinAlgError')),
                pair(step('direct', high_bad), step('half'), step('retry', low=low_bad)),
                pair(step('direct', high_bad), step('half', high_bad, low_bad)),
                pair(step('direct'), passed=True)]
        result = failures._counts(rows)
        self.assertEqual(result['pairs'], 4)
        self.assertEqual(result['accepted'], 1)
        self.assertEqual(result['half_passed_full_failed'], 2)
        self.assertEqual(result['stages']['retry']['by_exception'], {'linear_algebra': 1})
        self.assertEqual(result['stages']['half']['both_failed'], 1)
        self.assertEqual(result['final'], dict(both_passed=1, high_only_failed=1, low_only_failed=1,
                                               both_failed=0, exception=1))

    def test_invalid_continuation_or_exception_cannot_enter_counts(self):
        high_bad = signed(1, raw=1.e-6)
        for steps in ([step('direct', high_bad)], [step('direct'), step('half')],
                      [step('direct', high_bad), step('half')],
                      [step('direct', high_bad), dict(label='half', failure='unknown')]):
            with self.assertRaises(ValueError):
                pair(*steps)

    def test_recovers_inequality_on_omitted_low_successor(self):
        t = SimpleNamespace(m=SimpleNamespace(p=SimpleNamespace(debt_floors=[-.5] * 3)), ns=27,
                            allocation=lambda x, v: {})
        x = [np.zeros((1, 27)), np.zeros((8, 27))]
        v = [np.zeros((1, 32)), np.zeros((8, 32))]

        def full(t, x, z):
            y = np.zeros((len(x), 16, 27))
            y[:, ::2, 3] = -1.
            y[:, ::2, 13] = -.61
            return y

        def detail(t, states, z):
            values = {k: np.ones(len(states)) for k in failures.STRICT | {'urgency', 'inv', 'debt_D'}}
            negative = states[:, 3] < 0.
            values['net_spot'][negative] = -.2
            values['unused_mica'][negative] = 0.
            values['inv'][:] = 0.
            return {'margins': values}

        check = dict(scan=dict(bad=dict(strict=-.2), failed=dict(debt_inherited=.61 - .5)))
        with patch.object(failures, 'H', 1), patch.object(failures.ck.timed, 'transition', full), \
             patch.object(failures.book, 'detail', detail):
            self.assertEqual(failures._recover(t, x, v, check),
                             {'net_spot', 'unused_mica', 'inherited_debt_D_floor'})

    def test_crosscheck_keeps_rejected_pairs_in_full_window(self):
        missing = (failures.DAYS[0], 3)
        seen = {(d, k): (d, k) != missing for d in failures.DAYS for k in range(8)}
        good = pair(step('direct'), passed=True)
        bad = pair(step('direct', signed(1, raw=1.e-6)), dict(label='half', failure='RuntimeWarning'))
        counts = failures._counts([good] * 175 + [bad])
        scan = signed(1)['scan']
        issued = dict(audit=dict(attempts=176, accepted=175, retries=0, branches=350 * failures.EDGES,
                                 max_raw=0., max_scaled=0., max_initial=0.),
                      scored=dict(coverage=dict(targets=22, dates=list(failures.DAYS[1:]),
                                                missing={missing[0]: dict(missing_pairs=[3])})))
        failures._crosscheck(issued, seen, [scan] * 350, counts)
        corrupt = deepcopy(issued)
        corrupt['scored']['coverage']['missing'][missing[0]]['missing_pairs'] = [4]
        with self.assertRaisesRegex(ValueError, 'complete and incomplete'):
            failures._crosscheck(corrupt, seen, [scan] * 350, counts)
        del seen[missing]
        with self.assertRaisesRegex(ValueError, 'acceptance and original residual'):
            failures._crosscheck(issued, seen, [scan] * 350, counts)

    def test_run_binds_both_lanes_to_distinct_editions_on_complete_window(self):
        base = failures.ROOT.parent / 'synthetic_study'
        group = 'i1_free'
        local, origin, receipt = 'a' * 64, 'b' * 64, 'c' * 64
        stamp = dict(id=558, ix=1, mode='free', local=local, origin=origin, sha256_lf={})
        payloads = {base / '历史支撑557' / group / 'audit.json': (
            dict(details={d: dict(response=dict(nearest=dict(control=[0., 0.]))) for d in failures.DAYS}), local)}
        issued = dict(local=local, audit=dict(attempts=176, retries=0, accepted=176,
                                              branches=352 * failures.EDGES, max_raw=0., max_initial=0., max_scaled=0.),
                      scored=dict(id=559, family=558, policy=group,
                                  coverage=dict(targets=22, dates=list(failures.DAYS), missing={})))
        for edition in 'AB':
            payloads[base / '历史核验560' / group / edition / 'audit.json'] = (deepcopy(issued), receipt)
        for lane in range(2):
            folder = base / '开盘扰动558' / group / f'lane{lane}'
            items = []
            for day in failures.DAYS:
                for k in range(lane, 8, 2):
                    key = dict(**stamp, day=day, sign=2*k+1, month=day, layer=1,
                               cover=.7, ratio=1.37, delta=[0., 0.])
                    payloads[folder / day / f'pair{k}' / 'audit.json'] = (
                        dict(key=key, passed=True, steps=[step('direct', signed(2*k+1), signed(2*k))]), receipt)
                    items.append(dict(day=day, pair=k, passed=True, receipt=receipt))
            payloads[folder / 'index.json'] = (dict(**stamp, lane=lane, items=items), receipt)
            payloads[folder / 'review.json'] = (dict(first=receipt, edition='B', accepted=88), receipt)
        with patch.object(failures, '_private', side_effect=lambda path, base: payloads[path]), \
             patch.object(failures, 'fingerprints', return_value={}), patch.object(failures, 'check_hashes'), \
             patch.object(failures, 'read', return_value={'id': 569}), \
             patch.object(type(base), 'samefile', return_value=False):
            counts = failures.run(base, 1, 'free')
            self.assertEqual((counts['months'], counts['pairs'], counts['accepted']), (22, 176, 176))
            lane = base / '开盘扰动558' / group / 'lane1' / 'index.json'
            payloads[lane][0]['items'][0]['pair'] = 3
            with self.assertRaisesRegex(ValueError, 'matching #558 lane and B seal'):
                failures.run(base, 1, 'free')


if __name__ == '__main__':
    unittest.main()
