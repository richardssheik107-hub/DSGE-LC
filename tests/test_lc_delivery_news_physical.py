"""Synthetic-only histories for #566. No archived decisions or market inputs."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_news_physical as s


class Tree:
    prob = np.full(8, .125)
    m = SimpleNamespace(e=.45, loss=.9, tau=.25, late=.5, c0=SimpleNamespace(q=2.),
                        p=SimpleNamespace(inventory_survival=.9))

    def allocation(self, x, v):
        q, free, c = v[:, :3].T
        due = x[:, 19]
        nxt = (x[:, 5]+c)/2
        held = .5*nxt
        physical = free+held
        delivery = q+.9*(x[:, 18]+.5*due)-physical
        return dict(q=q, inv=free, c=c, due=due, due_next=nxt, ds=delivery-due,
                    physical_delivery=delivery, physical=physical, client=.25*held, earmarked=.75*held)

    def move(self, x, z):
        child = x.copy()
        for i, k in ((4, 'q'), (5, 'c'), (18, 'inv'), (19, 'due_next')):
            child[:, i] = z[k]
        return np.repeat(child, 8, axis=0)


def make(t, j, revised, child=(2.2, .75, .5)):
    initial = np.zeros((1, 27))
    initial[0, [4, 5, 18, 19]] = (2., .5, .75, .5)
    x, v = [initial], []
    if revised:
        initial[0, [0, 1, 23]] = (.01, -.01, .01)
    for k in range(5):
        a = np.zeros((8**k, 32))
        a[:, :3] = (2., .75, .5)
        if revised and k == j-1:
            a[:, :3] = (2.1, 1.05, .7)
        if revised and k == j:
            a[:, :3] = child
        v.append(a)
        if k != 4:
            x.append(t.move(x[-1], t.allocation(x[-1], a)))
    return x, v


def pair(j, child=(2.2, .75, .5)):
    t = Tree()
    return s.inspect(t, *make(t, j, False), *make(t, j, True, child), j)


def dated(j, child=(2.2, .75, .5)):
    row = pair(j, child)
    arms = {}
    for arm in s.ARMS:
        q = row[arm]['values']
        note = dict(month='origin', child_layer=j, branches=8**(j+1),
                    stock_down=float((q['log_physical'] < -s.storage.DEAD).mean()),
                    mean=[0., float(q['log_output'].mean()), float(q['log_physical'].mean()), 0.])
        arms[arm] = dict(series={'goal':note})
    return {k:row for k in range(8)}, dict(arms=arms)


def target(j, child=(2.2, .75, .5)):
    return s.target(*dated(j, child), 'goal', 'origin', j)


def window():
    ordinary, delayed = target(1), target(2)
    return {d:deepcopy(delayed if d == s.storage.DELAYED else ordinary) for d in s.src.DAYS}


class NewsPhysicalTest(unittest.TestCase):
    def test_distinct_parent_loss_due_and_accumulation(self):
        for j in (1, 2):
            r = target(j)
            old, new = [r[k]['means'] for k in s.ARMS]
            # End stock increases from 1 to 1.05 while the new parent holds 1.35.
            self.assertAlmostEqual(old['physical'], 0.)
            self.assertAlmostEqual(new['physical'], -.15)
            self.assertAlmostEqual(new['opening'], .675)
            self.assertAlmostEqual(new['closing'], .525)
            self.assertAlmostEqual(new['protected'], 0.)
            self.assertAlmostEqual(new['flexible'], -.15)
            self.assertAlmostEqual(new['due']-old['due'], .05)
            self.assertAlmostEqual(new['loss']-old['loss'], .0175)
            self.assertAlmostEqual(new['output']-old['output'], .1)
            self.assertAlmostEqual(new['delivery']-old['delivery'], .2325)
            self.assertAlmostEqual(new['log_output'], np.log(2.2/2.1))

    def test_corners_are_incidence_not_declining_stock(self):
        rows = window()
        rows[s.storage.DELAYED] = target(2, (2.2, 0., .5))
        out = s.summary(rows)
        stats = out['diagnostics']
        self.assertEqual(stats['558']['target_corner'], 1)
        self.assertEqual(stats['558']['parent_corner'], 0)
        self.assertEqual(stats['558']['down_without_corner'], 21)
        self.assertEqual(stats['558']['down_with_flexible_draw'], 22)
        self.assertEqual(stats['difference']['delivery_offsets_gain'], 22)
        self.assertEqual(stats['difference']['higher_end_but_no_accumulation_gain'], 21)
        def validate(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    self.assertNotIn(k, rows)
                    validate(v)
            else:
                self.assertIs(type(obj), int)
                self.assertTrue(0 <= obj <= 22)
        validate(json.loads(json.dumps(out, allow_nan=False)))

    def test_protected_change_and_loss_are_distinct(self):
        # New inherited 1.35. Ending 1.4 from .95 flexible + .45 protected.
        row = target(1, (2.2, .95, 1.1))
        rows = dict.fromkeys(s.src.DAYS, row)
        # Delay case ends at 1.34, just below 1.35 despite output above deliveries.
        rows[s.storage.DELAYED] = target(2, (2.2, 1.04, .5))
        diff = s.summary(rows)['diagnostics']['difference']
        self.assertEqual(diff['protected_absorbs_net_gain'], 21)
        self.assertEqual(diff['loss_takes_remainder'], 1)
        self.assertEqual(diff['delivery_offsets_gain'], 0)
        self.assertEqual(diff['net_accumulation_up'], 21)

    def test_check_entire_tree_including_terminal(self):
        t = Tree()
        x, v = make(t, 1, True)
        original = t.allocation
        def wrong(state, controls):
            z = original(state, controls)
            if state is x[4]:
                for k in ('physical_delivery', 'ds'):
                    z[k][:2] += [.01, -.01]
            return z
        t.allocation = wrong
        with self.assertRaisesRegex(ValueError, 'spoilage'):
            s.tree(t, x, v, 1)

    def test_reject_wrong_parent_and_mismatched_snapshot(self):
        t = Tree()
        x, v = make(t, 2, True)
        x[2][:, 19] = .5
        with self.assertRaisesRegex(ValueError, 'transition order'):
            s.tree(t, x, v, 2)
        pairs, scored = dated(2)
        scored['arms']['558']['series']['goal']['mean'][1] = 0.
        with self.assertRaisesRegex(ValueError, 'growth'):
            s.target(pairs, scored, 'goal', 'origin', 2)

    def test_incomplete_support_is_withheld(self):
        rows = window()
        rows[s.storage.DELAYED] = None
        self.assertEqual(s.summary(rows), dict(expected=22, covered=21, missing=1, diagnostics=None))
        del rows[s.storage.DELAYED]
        with self.assertRaises(ValueError):
            s.summary(rows)
        pairs, scored = dated(1)
        del pairs[1]
        with self.assertRaisesRegex(ValueError, 'Eight'):
            s.target(pairs, scored, 'goal', 'origin', 1)

    def test_mismatched_private_means_even_when_counts_agree(self):
        a = window()
        b = deepcopy(a)
        b[s.storage.DELAYED]['558']['means']['due'] += .00001
        self.assertEqual(s.summary(a), s.summary(b))
        with (patch.object(s, 'fingerprints', return_value={}), patch.object(s, 'digest', return_value='pin'),
              patch.object(s, 'read', return_value={'id':566, 'scored':{}}),
              patch.object(s, 'check_hashes'), patch.object(s, 'edition_rows', side_effect=[a, b])):
            with self.assertRaisesRegex(ValueError, 'edition results'):
                s.run(s.ROOT.parent/'synthetic', 1, 'free')

    def test_attested_loader_all_pairs_and_one_failed_representative(self):
        base = s.ROOT.parent/'synthetic'
        skipped = s.src.DAYS[0]
        slots = {(d, k):dict(receipt='pin', passed=(d, k) != (skipped, 4))
                 for d in s.src.DAYS for k in range(8)}
        dates = list(s.src.DAYS[1:])
        news, terms = {}, {}
        cases = {j:dated(j) for j in (1, 2)}
        arms = {a:dict(series={}) for a in s.ARMS}
        for d in s.src.DAYS:
            m, layer = s.report.score.market.opening(d)
            news.setdefault(m, dict(layers={}))['layers'][d] = layer-2
            terms[d] = dict(response=dict(nearest=dict(control=[0., 0.])))
            if d in dates:
                for a in s.ARMS:
                    row = cases[layer-1][1]['arms'][a]['series']['goal']
                    arms[a]['series'][d] = dict(row, month=m)
        scored = dict(id=559, family=558, policy='i1_free', arms=arms,
                      coverage=dict(targets=22, dates=dates, missing={skipped:dict(missing_pairs=[4])}),
                      conditioning_fit=dict(monthly={d:dict(control=[0., 0.]) for d in dates}))
        note = dict(scored=scored, local='known', audit=dict(attempts=176, accepted=175))
        def source(d, k):
            m, layer = s.report.score.market.opening(d)
            return dict(day=d, month=m, layer=layer-1, sign=2*k+1), [[0]], None
        def load(t, p, key, replay):
            self.assertIs(replay, False)
            row = slots[key['day'], key['sign']//2]
            return row, ([[0]], None) if row['passed'] else None
        prepared = (Tree(), source, dict(local='known'), news, terms)
        with (patch.object(s.src, 'prepare', return_value=prepared),
              patch.object(s.report, 'attest', return_value=(base, slots)),
              patch.object(s, 'digest', return_value='pin'),
              patch.object(s.src, 'identity'), patch.object(s.src, 'load', side_effect=load) as calls,
              patch.object(s, 'inspect', side_effect=lambda *args:cases[args[-1]][0][0])):
            rows = s.edition_rows(base, 1, 'free', 'A', note)
            self.assertEqual(calls.call_count, 176)
            self.assertEqual(s.summary(rows)['covered'], 21)
            self.assertIsNone(s.summary(rows)['diagnostics'])
