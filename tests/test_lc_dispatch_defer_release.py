"""Synthetic receipts and calendar-weight checks for #659 and #661."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_defer_solve as solve
from scripts.lc_evidence import dispatch_defer_release as release, dispatch_defer_joint as joint


def schedule():
    return [(d, solve.inputs.market.market.opening(d)[1]-1) for d in release.DAYS]


def case(layer):
    n = 8**layer
    depth = 4-layer
    parents = (4096-n)//7

    def measure(value):
        return dict(raw=[value]*(depth+1), score=[value]*(depth+1), merit=value, limit=value)

    head = dict(parent=dict(layer=layer), first=measure(.001), nested=1.e-11)
    trial = dict(sha='candidate', trace=[dict(alpha=0., **head['first']), dict(alpha=.5, **measure(1.e-10))])
    keys = ('raw', 'scaled', 'transition', 'defer_kkt', 'defer_kkt_scaled', 'ledger',
            'defer_gate', 'defer_reversal', 'dispatch_queue', 'dispatch_order', 'defer_derivative')
    maximum = dict.fromkeys(keys, 0.)
    maximum.update(raw=1.e-10, scaled=1.e-10, defer_kkt=1.e-8, defer_reversal=1.e-11)
    minimum = dict.fromkeys(('strict', 'collateral', 'debt_W', 'debt_I', 'wealth'), .125)
    audit = dict(passed=True, maxima=maximum, minima=minimum, bad={}, failed={}, limit=1.e-10,
                 choice=dict(lower=n-2, interior=1, upper=1),
                 branches=dict(roots=n, depth=depth, parents=parents, signed_parents=2*parents,
                               edges=32*parents, leaves=4096),
                 counts=dict(terminal_nodes=16384, nodes=4*(parents+4096)-2*n))
    return None, head, trial, audit


def panel():
    return {(d, k): case(layer) for d, layer in schedule() for k in range(8)}


class Release(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(release, 'signature', return_value='code'))
        self.enterContext(patch.object(release, 'read', return_value={}))
        self.enterContext(patch.object(release.signal, 'verify'))

    def verify(self, summary):
        return release.verify(dict(id=659, source='code', summary=summary))

    def test_complete_signed_ensemble_and_totals(self):
        rows = panel()
        for _, head, trial, audit in rows.values():
            release.check(audit, trial, head)
        summary = release.tally(rows)
        self.assertEqual(summary, dict(attempts=176, passed=176, numerical_errors=0, internal=176,
                                       choice=dict(lower=1504, interior=176, upper=176),
                                       roots=1856, edges=32*(168*584+8*576), terminal_checks=16384*176,
                                       max_steps=1, nesting=1.e-11, worst_residual=1.e-10,
                                       worst_check=1.e-8, strict_min=.125, failed_checks=[]))
        self.assertEqual(len(self.verify(summary)), 64)
        for change in (dict(attempts=175), dict(roots=1855), dict(edges=summary['edges']-1),
                       dict(terminal_checks=16384*175), dict(internal=177), dict(max_steps=19),
                       dict(strict_min=0.), dict(failed_checks=['ledger']),
                       dict(choice=dict(lower=1504, interior=True, upper=351))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.verify(dict(summary, **change))

    def test_rejects_partial_census_incomplete_checks_and_altered_start(self):
        _, head, trial, original = case(2)
        for section, key, value in (('branches', 'signed_parents', 576), ('branches', 'roots', 8),
                                    ('counts', 'terminal_nodes', 4096), ('counts', 'nodes', 18559),
                                    ('choice', 'lower', 61), ('choice', 'upper', True),
                                    ('maxima', 'ledger', np.nan), ('maxima', 'defer_kkt', -1.),
                                    ('maxima', 'dispatch_order', None), ('minima', 'wealth', None)):
            audit = deepcopy(original)
            if value is None:
                audit[section].pop(key)
            else:
                audit[section][key] = value
            with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                release.check(audit, trial, head)
        for altered in (dict(trial, error='ArithmeticError'), dict(trace=trial['trace']),
                        dict(trial, trace=trial['trace'][1:])):
            with self.assertRaises(ValueError):
                release.check(original, altered, head)

    def test_no_subset_after_signed_and_numerical_failures(self):
        rows = panel()
        (_, head, trial, audit), (_, head2, trial2, audit2) = list(rows.values())[:2]
        audit['maxima']['defer_reversal'] = float(np.nextafter(1.e-11, np.inf))
        audit['minima']['collateral'] = 0.
        with self.assertRaisesRegex(ValueError, 'Independent verdict'):
            release.check(audit, trial, head)
        audit.update(passed=False, bad=dict(collateral=0.),
                     failed=dict(defer_reversal=audit['maxima']['defer_reversal']))
        release.check(audit, trial, head)
        trial2.pop('sha')
        trial2['error'] = 'LinAlgError'
        with self.assertRaises(ValueError):
            release.check(audit2, trial2, head2)
        failure = dict(passed=False, error='LinAlgError')
        release.check(failure, trial2, head2)
        rows[list(rows)[1]] = (None, head2, trial2, failure)
        summary = release.tally(rows)
        self.assertEqual((summary['passed'], summary['internal'], summary['numerical_errors']), (174, 175, 1))
        self.assertIsNone(summary['choice'])
        self.assertEqual(summary['failed_checks'], ['collateral', 'defer_reversal'])
        self.verify(summary)
        with self.assertRaisesRegex(ValueError, 'No survivor'):
            self.verify(dict(summary, choice=audit['choice']))
        rows.pop(next(iter(rows)))
        with self.assertRaisesRegex(ValueError, 'All enrolled'):
            self.verify(release.tally(rows))


class Joint(unittest.TestCase):
    def test_eligibility_is_paired_and_strict_in_model_units(self):
        tol = joint.TOL
        over = np.nextafter(tol, np.inf)
        g = np.array([-over, -over, -tol, -tol, 0., tol])
        u = np.array([over, tol, over, tol, 0., over])
        self.assertEqual(joint.eligibility(g, u), dict(both=1, only_marginal=1, only_actual=2, neither=2))
        for a, b in ((g[:-1], u), (g[:, None], u[:, None]), (g, np.full_like(u, np.nan))):
            with self.assertRaises(ValueError):
                joint.eligibility(a, b)

    def test_single_deeper_date_counts_once_and_each_demand_half_is_paired(self):
        calendar = schedule()
        self.assertEqual(tuple(joint.DATES), tuple(d for d, _ in calendar))
        self.assertEqual(sorted(layer for _, layer in calendar), [1]*21+[2])
        q, stock = (joint.KEYS.index(k) for k in ('q', 'next_stock'))
        changes = []
        for _, layer in calendar:
            a = np.zeros((8**(layer+1), len(joint.KEYS)))
            blocks = a.reshape(-1, 8, len(joint.KEYS))
            blocks[:, :4, q], blocks[:, 4:, q] = (-1., 3.) if layer == 1 else (5., -1.)
            blocks[:, :4, stock], blocks[:, 4:, stock] = -2., 2.
            changes.append(a)
        self.assertEqual(sum(map(len, changes)), 1856)
        result = joint.impact(changes)
        for label, total, positive, negative in (('all', 23, 22, 0), ('low', -16, 1, 21), ('high', 62, 21, 1)):
            row = result[label]
            self.assertAlmostEqual(row['mean']['q'], total/22)
            self.assertEqual((row['positive']['q'], row['negative']['q']), (positive, negative))
        self.assertNotAlmostEqual(result['all']['mean']['q'], np.concatenate(changes)[:, q].mean())
        self.assertEqual(result['all']['positive']['next_stock'], 0)
        self.assertEqual(result['all']['negative']['next_stock'], 0)
        self.assertEqual(result['low']['negative']['next_stock'], 22)
        self.assertEqual(result['high']['positive']['next_stock'], 22)
        for invalid in (changes[:-1], changes+changes[:1], [changes[0][:-1], *changes[1:]],
                        [np.full_like(changes[0], np.inf), *changes[1:]]):
            with self.assertRaisesRegex(ValueError, 'Complete physical'):
                joint.impact(invalid)

    def test_joint_stops_before_market_on_missing_or_rejected_forest(self):
        rows = panel()
        with (patch.object(joint, 'signature', return_value='code'),
              patch.object(joint, 'read', return_value=dict(summary=release.tally(rows))),
              patch.object(release, 'verify'), patch.object(joint.levels, 'verify'),
              patch.object(release, 'review', return_value=rows),
              patch.object(joint.trace, 'load') as load):
            key = next(iter(rows))
            missing = rows.pop(key)
            with self.assertRaisesRegex(ValueError, 'No partial series'):
                joint.project(None, None)
            rows[key] = missing
            missing[-1]['passed'] = False
            with self.assertRaisesRegex(ValueError, 'No partial series'):
                joint.project(None, None)
            load.assert_not_called()

    def test_pieces_requires_the_exact_date_pair_and_signed_parent(self):
        day, layer = schedule()[0]
        for bad_day, pair, seal in ((joint.DATES[1], 0, 'parent'), (day, 1, 'parent'), (day, 0, 'other')):
            stream = iter([(bad_day, pair, layer, None, ([], []), seal)])
            rows = {(day, 0): (None, dict(parent='parent'), {}, dict(passed=True))}
            with (patch.object(joint.solve.inputs, 'generate', return_value=stream),
                  patch.object(joint.solve, 'load') as load, self.assertRaisesRegex(ValueError, 'matched candidate')):
                joint.pieces(None, None, rows, None)
            load.assert_not_called()

    def test_joint_certificate_reconciles_both_counts_and_all_predeclared_windows(self):
        refs = {release.PUBLIC: dict(summary=release.tally(panel())), joint.REG: dict(id=661),
                joint.levels.PUBLIC: {}, joint.signal.PUBLIC: dict(series={solve.RULE: dict(profitable=176)})}
        self.enterContext(patch.object(joint, 'read', side_effect=refs.__getitem__))
        self.enterContext(patch.object(joint, 'signature', return_value='code'))
        self.enterContext(patch.object(joint.levels, 'verify'))
        self.enterContext(patch.object(release, 'verify'))
        # One predicted and two actual deferrals per opening, including the deeper date.
        g, u, changes = [], [], []
        for _, layer in schedule():
            n = 8**(layer+1)
            g.append(np.r_[-np.ones(8), np.zeros(n-8)])
            u.append(np.r_[np.ones(16), np.zeros(n-16)])
            changes.append(np.zeros((n, len(joint.KEYS))))
        counts = joint.eligibility(np.concatenate(g), np.concatenate(u))
        probability = float(np.mean([(a > joint.TOL).mean() for a in u]))
        self.assertEqual(counts, dict(both=176, only_actual=176, only_marginal=0, neither=1504))
        self.assertNotAlmostEqual(probability, 352/1856)
        branch = {k: [0]*len(joint.market.COLS) for k in ('reference_dates', 'candidate_dates',
                  'reference_mass', 'candidate_mass', 'gained_dates', 'lost_dates')}
        market = dict(n=22, band=.01, columns=list(joint.market.COLS),
                      conditional_means=dict(full=dict(paired=22), early=dict(paired=6)),
                      branches={mode: deepcopy(branch) for mode in joint.market.MODES})
        physical = {k: dict(n=n, stock=dict(mean_error=dict(flat=dict(support=n))))
                    for k, n in (('all', 22), ('build', 11))}
        for mode in joint.market.MODES:
            physical['all']['joint_'+mode] = {k: dict(support=0, mass=0.) for k in ('reference', 'candidate')}
        metrics = dict(pq_sign=0, builds=0, draws=0, same_sign_close=0)
        body = dict(id=661, source='code', eligibility=counts, probability=probability, dates_any=22,
                    baseline=metrics, revised=metrics, impact=joint.impact(changes), market=market,
                    physical=physical)
        self.assertEqual(len(joint.verify(body)), 64)
        for change in (dict(neither=1503), dict(only_actual=175, neither=1505),
                       dict(only_marginal=1, neither=1503)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'Actual and marginal'):
                joint.verify(dict(body, eligibility=dict(counts, **change)))
        for segment in ('full', 'early'):
            altered = deepcopy(body)
            altered['market']['conditional_means'][segment]['paired'] -= 1
            with self.assertRaisesRegex(ValueError, 'No shortened support'):
                joint.verify(altered)
        physical['build']['stock']['mean_error']['flat']['support'] -= 1
        with self.assertRaisesRegex(ValueError, 'All measured stock'):
            joint.verify(body)
