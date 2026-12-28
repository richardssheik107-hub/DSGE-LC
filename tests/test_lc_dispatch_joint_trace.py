import math
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_joint_trace as trace


def ledger(m, parent, older, q, c, stock, spot, basis):
    r, survival = m.pickup_r, m.loss
    due = (3 * parent['c'] + older) / 4
    due_next = (3 * c + parent['c']) / 4
    held = r * parent['c']
    picked = (.75 - r) * parent['c'] + (.25 + survival * r) * older
    reserve = due_next / (4 * survival)
    batch = 3 * due / 4 + reserve
    gate = q + survival * parent['plant_stock'] - stock
    return dict(q=q, c=c, plant_stock=stock, spot=spot, forward=spot * math.exp(basis),
                due=due, due_next=due_next, held=held, held_old=r * older,
                picked=picked, gate_out=gate, ds=gate - picked, planned=q + 3,
                inv=stock - held - reserve, batch_new=batch, unassigned=q - batch,
                earmarked=reserve / 2, client=reserve / 2,
                q_sc=q / 2, q_mica=3 * q / 8, q_salt=q / 8)


def example(j, defer):
    m = SimpleNamespace(e=.25, late=.25, loss=.875, pickup_r=defer)
    states = [np.zeros((8**i, 27)) for i in range(5)]
    controls = [np.zeros((8**i, 32)) for i in range(5)]
    parent = []
    current = []
    following = []
    for i in range(8**(j - 1)):
        opening = dict(c=9 + i, plant_stock=39 + i)
        a = ledger(m, opening, 8, 60 + 9 * i, 16 + i, 41 + i, 11, .02)
        states[j - 1][i, 5] = opening['c']
        parent.append(a)
        for b in range(8):
            sign = -1 if b < 4 else 1
            other = b % 4
            q = 84 + 2 * i + (3 + i) * sign + 2 * other
            c = 21 + i + sign * (2 + other)
            z = ledger(m, a, opening['c'], q, c, 45 + i + sign + other,
                       12 + sign + other, sign * .03)
            index = len(current)
            current.append(z)
            states[j][index, [4, 5, 17, 18, 19]] = [a[k] for k in ('q', 'c', 'planned', 'inv', 'due_next')]
            for f in range(8):
                following.append(ledger(m, z, a['c'], 110 + i + b + f, 27 + b + f,
                                        47 + i + 2 * b + f, 14 + b + f, .01 * (f - b)))
    tables = {id(states[j - 1 + k]): rows for k, rows in enumerate((parent, current, following))}

    def allocate(states, controls):
        rows = tables[id(states)]
        return {key: np.array([row[key] for row in rows]) for key in rows[0]}

    return SimpleNamespace(m=m, allocation=allocate), states, controls, parent, current, following


def expected_row(z, previous, q, survival):
    fields = dict(z)
    fields.update(batch=z['batch_new'], flex=z['ds'], free_end=z['inv'], level=z['plant_stock'],
                  loss=(1 - survival) * previous['plant_stock'], stock=z['plant_stock'] - previous['plant_stock'])
    result = {key: val / q for key, val in fields.items()}
    result.update(logspot=math.log(z['spot']), logbasis=math.log(z['forward']) - math.log(z['spot']))
    return [result[key] for key in trace.MEASURES]


class JointTraceTests(unittest.TestCase):
    def test_level_units_use_the_same_own_parent_at_both_horizons(self):
        for j, defer in product((1, 2), (0., .09375)):
            with self.subTest(j=j, defer=defer):
                t, x, v, parents, now, children = example(j, defer)
                current, following = trace.next_flows(t, x, v, j)
                extracted = trace.flow.extract(t, x, v, j)
                np.testing.assert_allclose(current[:, :9], np.column_stack([extracted[k] for k in trace.MEASURES[:9]]),
                                           atol=1.e-12, rtol=0)
                for i, z in enumerate(now):
                    a = parents[i // 8]
                    rows = children[8 * i:8 * (i + 1)]
                    np.testing.assert_allclose(current[i], expected_row(z, a, a['q'], t.m.loss), rtol=0, atol=1.e-12)
                    next_row = np.mean([expected_row(c, z, a['q'], t.m.loss) for c in rows], axis=0)
                    np.testing.assert_allclose(following[i], next_row, rtol=0, atol=1.e-12)
                    self.assertNotAlmostEqual(following[i, 0], np.mean([c['q'] for c in rows]) / z['q'])
                    self.assertNotAlmostEqual(following[i, -2], math.log(np.mean([c['spot'] for c in rows])))
                a, b = [dict(zip(trace.MEASURES, trace.paired(layer), strict=True)) for layer in (current, following)]
                trace.identities(a, b, defer)
                self.assertAlmostEqual(b['picked'], (.75 - defer) * a['c'])

    def test_paired_matches_nuisance_signs_within_each_parent(self):
        t, x, v, parents, _, _ = example(2, .09375)
        current, following = trace.next_flows(t, x, v, 2)
        for layer in (current, following):
            expected = sum(layer[8 * i + 4 + b] - layer[8 * i + b]
                           for i in range(len(parents)) for b in range(4)) / (4 * len(parents))
            np.testing.assert_allclose(trace.paired(layer), expected, rtol=0, atol=1.e-12)
            parent_order = np.arange(len(parents))[::-1]
            reversed_blocks = layer.reshape(len(parents), 8, -1)[parent_order].reshape(layer.shape)
            np.testing.assert_allclose(trace.paired(reversed_blocks), expected, rtol=0, atol=1.e-12)
        for bad in (current[:-1], current + np.nan, current[:, 0]):
            with self.assertRaises(ValueError):
                trace.paired(bad)

    def test_detects_uncompensated_future_pickup_error(self):
        t, x, v, _, _, children = example(2, .09375)
        children[-1]['picked'] += .01
        with self.assertRaises(AssertionError):
            trace.next_flows(t, x, v, 2)

    def test_date_means_are_equal_weight_with_both_target_depths(self):
        contrasts = []
        for depth in (1, 2):
            t, x, v, _, _, _ = example(depth, .09375)
            contrasts.append(np.stack([trace.paired(layer) for layer in trace.next_flows(t, x, v, depth)]))
        changes = np.stack([contrasts[0]] * 7 + [contrasts[1]] * 15)
        summary = trace.reduce_contrasts(changes, .09375)
        for i, row in enumerate(summary):
            expected = (7 * contrasts[0][i] + 15 * contrasts[1][i]) / 22
            np.testing.assert_allclose([row['average'][k] for k in trace.MEASURES], expected, rtol=0, atol=1.e-12)
            self.assertNotAlmostEqual(row['average']['q'], (7 * contrasts[0][i, 0] + 120 * contrasts[1][i, 0]) / 127)
        with self.assertRaises(ValueError):
            trace.reduce_contrasts(changes[:-1], .09375)
