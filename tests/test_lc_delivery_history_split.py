"""Synthetic only. No history archives, model construction or market data."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_history_split as s

market = s.market


def example(n=8):
    price = np.exp(np.arange(n)*.01)
    q = price**2
    p = np.column_stack((price, q, q/2, price*np.exp(.1)))
    plan = q*np.exp(-.2)
    child = np.repeat(p, 8, axis=0)
    shock = np.tile(np.linspace(-.02, .02, 8), n)
    child[:, 0] *= np.exp(.05+shock)
    child[:, 1] *= np.exp(-.1-shock)
    child[:, 3] = child[:, 0]*np.exp(-.3)
    inherited = np.repeat(np.column_stack((q, p[:, 3], plan)), 8, axis=0)
    changes, = market.transitions({1:p, 2:child}, 2, 1)
    return p, child, plan, inherited, changes


def fixture():
    info, terms, panel, series = {}, {}, {}, {}
    for d in market.seq.DAYS:
        m, j = market.opening(d)
        info.setdefault(m, dict(amount=.5, dates=[]))['dates'].append(d)
        terms[d] = np.array([.1, -.05, -.2, .1])
        panel[d] = dict(spot=-.1, prev=-.1, g=.2, steel=.3, primary=-.3, stock=0., basis=-.1, signal=.4)
        series[d] = market.measure(example(8**(j-1))[-1], m, j)
    for k in range(26-len(info)):
        info[f'other{k}'] = dict(amount=.5, dates=[])
    available = market.monthly(series, list(market.seq.DAYS), panel)
    model = dict(series=series, coverage=dict(expected=22, n=22, missing={}), monthly=dict(available=available))
    return info, terms, panel, model


class SplitTest(unittest.TestCase):
    def test_paths_and_delayed_layer(self):
        for n in (8, 64):
            np.testing.assert_allclose(s.split(*example(n)), [.1, -.05, -.2, .1], atol=1.e-12)

    def test_two_targets_one_synthetic_tree(self):
        # Include the full #535 levels and transition checks. No private loader.
        class Tree:
            ns, nu, prob = 27, 32, np.full(8, 1/8)
            m = SimpleNamespace(p=SimpleNamespace(inventory_survival=1.))

            def allocation(self, x, v):
                p, q, stock, f, plan = v[:, :5].T
                return dict(spot=p, q=q, physical=stock, forward=f, planned=plan, inv=stock,
                            client=0., earmarked=0., physical_delivery=q)

            def move(self, x, z):
                c = np.zeros((len(x), 27))
                for i, k in ((4, 'q'), (16, 'forward'), (17, 'planned')):
                    c[:, i] = z[k]
                return np.repeat(c, 8, axis=0)

        t = Tree()
        x, v = [np.zeros((1, 27))], []
        for j in range(6):
            p, q = np.exp(.1*j), 2*np.exp(-.2*j)
            a = np.zeros((8**j, 32))
            a[:, :5] = (p, q, 1., p*np.exp(.02*j), q*np.exp(.03*j))
            v.append(a)
            if j < 5:
                x.append(t.move(x[-1], t.allocation(x[-1], a)))
        month, _ = market.opening(market.seq.news.DELAYED)
        targets = market.calendar(fixture()[0])[month]
        self.assertEqual(set(targets.values()), {2, 3})
        y = market.levels(t, x, v, .5, 'ratio', 1, 3)
        series = {d:market.measure(market.transitions(y, j, 1)[0], month, j) for d, j in targets.items()}
        result = s.measure_tree(t, x, v, month, targets, .5, 'ratio', series)
        for d, j in targets.items():
            b, g = .02*(j-1), .03*(j-1)
            np.testing.assert_allclose(result[d], [b, .1-b, g, -.2-g], atol=1.e-12)
        series[d]['mean'][3] = 0.
        with self.assertRaisesRegex(ValueError, 'market receipt'):
            s.measure_tree(t, x, v, month, targets, .5, 'ratio', series)

    def test_swapped_plan_even_if_mean_unchanged(self):
        p, c, plan, inherited, changes = example()
        with self.assertRaises(ValueError):
            s.split(p, c, plan[::-1], inherited, changes)
        with self.assertRaises(ValueError):
            s.split(p, c, np.zeros(8), inherited, changes)

    def test_current_premium_and_every_branch(self):
        for col in range(4):
            args = example()
            args[-1][:2, col] += [.1, -.1]
            with self.assertRaises(ValueError):
                s.split(*args)

    def test_equal_date_weights_steel_and_replacement(self):
        _, terms, panel, model = fixture()
        out = s.summary(terms, model, panel)
        self.assertEqual(out['covered'], 22)
        spot, output, premium = (out['diagnostics'][k] for k in ('spot', 'output', 'premium'))
        for z in (spot, output):
            self.assertEqual(z['total']['hits'], 0)
            self.assertEqual(z['model_opposite'], 22)
            self.assertEqual(z['observed_opposite'], 0)
            self.assertEqual(z['observed_first_hits'], 22)
            self.assertEqual(z['first_minus_second_abs_error']['up'], 22)
            self.assertEqual(z['first_minus_second_rmse'], 'positive')
        self.assertEqual(spot['error_opposite'], 22)
        self.assertEqual(output['error_opposite'], 0)
        self.assertEqual(output['second']['hits'], 22)
        self.assertEqual(spot['second']['observed']['flat'], 22)
        self.assertEqual(premium['hits'], 22)
        self.assertEqual(premium['model']['down'], 22)

    def test_error_order_ties_and_cancellation(self):
        model = np.array([[.2, -.2], [1.e-10, 0.]])
        z = s.diagnose(model, np.zeros_like(model), model.sum(1), np.zeros(2))
        self.assertEqual(z['error_opposite'], 1)
        self.assertEqual(z['first_minus_second_abs_error']['flat'], 2)
        self.assertEqual(z['first_minus_second_rmse'], 'zero')
        self.assertEqual(z['total']['hits'], 2)
        self.assertEqual(z['observed_first_hits'], 1)
        a = model[:, 1:].copy()
        actual = np.zeros_like(model)
        model[:, 0] = 0.
        self.assertEqual(s.diagnose(model, actual, a.ravel(), actual.sum(1))['first_minus_second_rmse'],
                         'negative')

    def test_incomplete_calendar_cannot_select_survivors(self):
        _, terms, panel, model = fixture()
        d = market.seq.news.DELAYED
        del terms[d]
        with self.assertRaises(ValueError):
            s.summary(terms, model, panel)
        del model['series'][d]
        model['coverage'].update(n=21, missing={d: 'original'})
        self.assertEqual(s.summary(terms, model, panel), dict(expected=22, covered=21,
                                                             missing=1, diagnostics=None))

    def test_old_summary_tampering(self):
        _, terms, panel, model = fixture()
        model['monthly']['available']['market']['steel']['forecast']['direction_hits']['all'] = 1
        with self.assertRaises(ValueError):
            s.summary(terms, model, panel)

    def test_edition_replay_and_measurement_mismatch(self):
        info, terms, panel, model = fixture()
        t = SimpleNamespace(origin='start')
        signed, survey, details = {}, {}, {}
        previous = t.origin
        for month in sorted(info):
            key = dict(**info[month], month=month, previous=previous, denom='ratio')
            score = dict(limit=0.)
            first = dict(key=key, passed=True, artifact=month, scores=score, trace=[score],
                         scan=dict(branches=74896))
            signed[month] = (dict(passed=True), first, dict(passed=True, failed={}, denom='ratio',
                                cover=.5, scan=dict(branches=74896)))
            survey[month] = dict(cover=.5)
            details[month] = dict(quantity='contradicted')
            previous = month
        scored = dict(id=535, policy='i1_free', denominator='ratio', values=list(market.FIELDS),
                      market=panel, models={'532':model})
        receipt = dict(scored=scored, source='snapshot', verified='snapshot', details=details, missing={})
        study = Path.home()/'synthetic'
        def run(edition):
            return s.run(study, study/'base', 1, 'free', 'ratio', edition)
        def measure(t, x, v, month, targets, amount, denom, series):
            return {d:terms[d] for d in targets}
        with ExitStack() as stack:
            def mock(module, field, value):
                return stack.enter_context(patch.object(module, field, return_value=value))
            mock(s, 'digest', 'snapshot')
            mock(s, 'read', {})
            mock(s, 'fingerprints', {})
            mock(s, 'check_hashes', None)
            mock(s.report, 'compare', receipt)
            mock(s.report.replay, 'accepted', signed)
            mock(s.report.previous, 'observations', survey)
            mock(s.report.previous, 'assess', 'contradicted')
            mock(market.seq.market, 'panel', panel)
            mock(s.src, 'initialize', (t, info, {}, None, None))
            loader = mock(s.src, 'load', (None, None))
            recorder = stack.enter_context(patch.object(s, 'measure_tree', side_effect=measure))
            self.assertEqual(run('A'), run('B'))
            self.assertEqual(loader.call_count, 52)
            self.assertEqual(recorder.call_count, 2*len(market.calendar(info)))
            details[previous]['quantity'] = 'compatible'
            with self.assertRaisesRegex(ValueError, 'quantity measurement'):
                run('A')
