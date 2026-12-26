"""Synthetic one-lag stock and exit accounting. No archive or solve."""
from copy import deepcopy
from unittest.mock import patch
import unittest

import numpy as np

from scripts.lc_evidence import delivery_lag_physical as m


def arm(j, output, start, end, prior):
    n = 8**j
    loss = .1*start
    delivery = output-(end-start)-loss
    vals = dict(output=output, opening=start, closing=end, loss=loss, physical=end-start,
                delivery=delivery, due=.2, ds=delivery-.2, flexible=end-start, protected=0.,
                due_next=.2, after_delivery=output-delivery, log_output=np.log(output/prior),
                log_physical=np.log(end/start))
    return dict(values={k:np.full(n, value) for k, value in vals.items()},
                parent_corner=np.zeros(n//8, bool), corner=np.zeros(n, bool))


def fixture():
    records, panel = {}, {}
    arms = {'544':dict(series={}), '558':dict(series={})}
    for d in m.DAYS:
        month, layer = m.market.opening(d)
        j = layer-1
        pair = {'544':arm(j, 1.2, 1., 1.1, 1.), '558':arm(j, 1.1, 1.2, 1.1, 1.)}
        records[d] = {k:pair for k in range(8)}
        panel[d] = dict(cover=1.2, steel=0., primary=-.1, stock=np.log(1.2), g=.1, prev=.2,
                        signal=.01, basis=.02, spot=.03)
        for key, block in pair.items():
            vals = block['values']
            arms[key]['series'][d] = dict(month=month, child_layer=j, branches=8**(j+1),
                stock_down=float(key == '558'), mean=[0., vals['log_output'][0], vals['log_physical'][0], 0.])
    scored = dict(id=559, family=558, arms=arms, market=m.market.observation_data(panel),
                  coverage=dict(targets=22, dates=list(m.DAYS), missing={}))
    return records, scored, panel


class LagPhysicalTest(unittest.TestCase):
    def test_collect_only_delegates(self):
        args = (object(), [], [], [], [], 2)
        with patch.object(m.physical, 'inspect', return_value='receipt') as check:
            self.assertEqual(m.collect(*args), 'receipt')
            check.assert_called_once_with(*args)

    def test_steel_units_and_survey_convention(self):
        # Steel gross output 1.2, stock 0.6 from 0.5, implied exit 1.1.
        y = m.survey(dict(cover=.5, steel=np.log(1.2), stock=np.log(1.2)), .1)
        np.testing.assert_allclose(y, [1.2, .1, 1.1, 1.05, .05])
        with self.assertRaises(ValueError):
            m.survey(dict(cover=-.5, steel=0., stock=0.), .1)

    def test_branch_denominator_before_averaging(self):
        pairs = {k:{'544':arm(1, 2., 1., .5, 1. if k < 4 else 2.)} for k in range(8)}
        means, exits, rate = m.ratios(pairs, '544')
        self.assertAlmostEqual(rate, .1)
        np.testing.assert_allclose(means, [1.5, -.375, 1.875, 1.8, .075])
        self.assertNotAlmostEqual(means[0], 2./1.5)
        self.assertEqual(exits.shape, (64,))

    def test_two_directions_and_output_only_repair(self):
        observed = np.array([1., -.1, 1.1, 1., .1])
        # Exit is too low even at true Q, but one branch can match the sign.
        z = m.tests(np.array([1.1, .2, .9, .82, .08]), np.array([.65, 1.15]), observed)
        self.assertTrue(z['exit_too_low_when_required'])
        self.assertFalse(z['every_branch_requires_exit_change'])
        # At higher modeled production, overshooting the true C need not be necessary.
        z = m.tests(np.array([1.3, .2, 1.1, 1., .1]), np.array([1.1]), observed)
        self.assertTrue(z['observed_output_alone_restores_sign'])
        self.assertFalse(z['exit_change_required'])
        tied = m.tests(np.array([1.1, .1, 1., .9, .1]), np.array([1.]), observed)
        self.assertFalse(tied['observed_output_alone_restores_sign'])
        self.assertFalse(tied['exit_change_required'])

    def test_full_counts_and_no_relabeling_of_input(self):
        records, scored, panel = fixture()
        prior = deepcopy(scored)
        out = m.summary(records, scored, panel)
        self.assertEqual(scored, prior)
        self.assertNotIn('558', out['diagnostics'])
        exits = out['diagnostics']['net_exit']
        self.assertEqual(exits['544']['opposite_accumulation'], 0)
        self.assertEqual(exits['571']['exit_too_high_when_required'], 22)
        self.assertEqual(exits['571']['every_branch_requires_exit_change'], 22)
        self.assertEqual(exits['difference']['delivery_change_larger'], 22)
        self.assertEqual(exits['571']['implied_delivery_error_above_loss_error'], 22)
        def counts(node):
            if isinstance(node, dict):
                for k, value in node.items():
                    self.assertNotIn(k, m.DAYS)
                    counts(value)
            else:
                self.assertIs(type(node), int)
                self.assertTrue(0 <= node <= 22)
        counts(out)

    def test_any_missing_pair_suppresses_results(self):
        records, scored, panel = fixture()
        d = m.physical.storage.DELAYED
        del records[d][5]
        with self.assertRaises(ValueError):
            m.summary(records, scored, panel)
        scored['coverage']['dates'].remove(d)
        scored['coverage']['missing'][d] = dict(month=m.market.opening(d)[0], missing_pairs=[5])
        for z in scored['arms'].values():
            del z['series'][d]
        self.assertEqual(m.summary(records, scored, panel),
                         dict(expected=22, covered=21, missing=1, diagnostics=None))

    def test_mismatched_panel_and_unbalanced_exit_rejected(self):
        records, scored, panel = fixture()
        d = m.DAYS[0]
        panel[d]['steel'] = .5
        with self.assertRaisesRegex(ValueError, 'market input'):
            m.summary(records, scored, panel)
        panel[d]['steel'] = 0.
        records[d][0]['558']['values']['delivery'][0] += .01
        with self.assertRaisesRegex(ValueError, 'Net exits'):
            m.summary(records, scored, panel)
