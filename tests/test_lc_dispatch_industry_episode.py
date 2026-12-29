"""Synthetic #844 address and plant-gate checks, with no market input."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_industry_episode as src


def tree():
    m = SimpleNamespace(loss=.99, pickup_r=.09375, title_excluded=0., e=.25, flex_k=1., u=1.)
    X, V, data = [], [], {}
    for j in range(5):
        n = 8**j
        index = np.arange(n)
        q = 5. + .2*j + index*.001
        x = np.zeros((n, 27))
        v = np.zeros((n, 32))
        due = np.full(n, 1.3)
        held = .12 + index*.00001
        held_old = np.repeat(previous["held"], 8) if j else np.full(n, .12)
        picked = due-held+.99*held_old
        flex = 2.+index*.00001
        stock = .99*np.repeat(previous["plant_stock"], 8)+q-picked-flex if j else np.full(n, 6.)
        law = .25*due/.99
        z = dict(q=q, plant_stock=stock, picked=picked, ds=flex, spot=1.+.1*j+index*.00001,
                 forward=1.3 + .1*j + index*.00002, inv=stock-law-held,
                 earmarked=law/2., client=law/2., held=held, held_old=held_old,
                 due_next=due, due=due, gate_out=picked+flex, c=2.+index*.00001)
        if j:
            for col, k in {4:"q",5:"c",16:"forward",18:"inv",19:"due_next"}.items():
                x[:, col] = np.repeat(previous[k], 8)
        previous = z
        X.append(x)
        V.append(v)
        data[n] = z
    t = SimpleNamespace(m=m, mode="near", ix=1, closure="worker", extra=False,
                        allocation=lambda x,v: data[len(x)])
    return t, X, V, data


def mock_edge(*_):
    return {"restart": 0., "full_transition": 0.}


class Episode(unittest.TestCase):
    def test_registered_scope(self):
        self.assertEqual(src.EVENTS, ("2025-08", "2026-02"))
        self.assertEqual((len(src.DAYS), sum(src.N.values()), len(src.ref.PAIRS)), (22, 1856, 176))
        self.assertEqual(src.N["2026-03"], 512)
        self.assertNotIn("2025-04", src.DAYS)
        with self.assertRaises(ValueError):
            src.extract(".", "both")

    def test_three_steps_in_one_root(self):
        t, X, V, data = tree()
        with patch.object(src.ref.state, "_edge", side_effect=mock_edge) as edge:
            pair, path = src._recover(t, X, V, 1, True)
        self.assertEqual([q.args[1].shape[0] for q in edge.call_args_list], [1, 8, 64])
        j = 387
        for field, name in src.COLS.items():
            self.assertEqual(pair[field].shape, (8, 2))
            self.assertEqual(path[field].shape, (512, 4))
            expected = [data[8**i][name][j//8**(3-i)] for i in range(4)]
            np.testing.assert_array_equal(path[field][j], expected)
            np.testing.assert_array_equal(path[field][::64, :2], pair[field])
        monthly = {k: np.tile(v, (8,1)) for k,v in pair.items()}
        history = {k: np.tile(v, (8,1)) for k,v in path.items()}
        src._check_path(history, monthly)
        history["spot"][60, 1] += .01
        with self.assertRaisesRegex(ValueError, "ancestor prefix"):
            src._check_path(history, monthly)

    def test_delayed_month_uses_its_eight_parents(self):
        t, X, V, data = tree()
        with patch.object(src.ref.state, "_edge", side_effect=mock_edge) as edge:
            pair, ep = src._recover(t, X, V, 2, False)
        self.assertIsNone(ep)
        src._check_day(pair, 64)
        self.assertEqual(edge.call_args.args[1].shape[0], 8)
        np.testing.assert_array_equal(pair["stock"][:, 0], np.repeat(data[8]["plant_stock"], 8))
        np.testing.assert_array_equal(pair["stock"][:, 1], data[64]["plant_stock"])

    def test_rejects_failed_inheritance_even_when_gross_balance_holds(self):
        t, X, V, _ = tree()
        with patch.object(src.ref.state, "_edge", return_value={"restart": 1., "full_transition": 0.}):
            with self.assertRaisesRegex(ValueError, "native child order"):
                src._recover(t, X, V, 1, True)
        X[2][5, 16] += .1
        with patch.object(src.ref.state, "_edge", side_effect=mock_edge):
            with self.assertRaisesRegex(ValueError, "Inherited settlement"):
                src._recover(t, X, V, 1, True)

    def test_checks_gross_plant_stock_and_pickup_separately(self):
        t, X, V, data = tree()
        with patch.object(src.ref.state, "_edge", side_effect=mock_edge):
            data[8]["inv"][0] += .3
            data[8]["plant_stock"][0] += .3
            with self.assertRaisesRegex(ValueError, "gross plant balance"):
                src._recover(t, X, V, 1, False)
            data[8]["inv"][0] -= .3
            data[8]["plant_stock"][0] -= .3
            data[8]["held_old"][0] += .2
            with self.assertRaisesRegex(ValueError, "Physical contract pickup"):
                src._recover(t, X, V, 1, False)

    def test_trace_and_quantity_witnesses_are_address_specific(self):
        t, X, V, _ = tree()
        with patch.object(src.ref.state, "_edge", side_effect=mock_edge):
            pair, _ = src._recover(t, X, V, 1, False)
        cal = np.zeros((8, 4+len(src.trace.FIELDS)+2*len(src.trace.MEASURES)))
        q = pair["q"][:, 1]/pair["q"][:, 0]
        logp = np.log(pair["spot"][:, 1])
        fields = {
            "q": q, "picked": pair["picked"][:, 1]/pair["q"][:, 0],
            "flex": pair["flex"][:, 1]/pair["q"][:, 0],
            "stock": np.diff(pair["stock"], axis=1).ravel()/pair["q"][:, 0],
            "level": pair["stock"][:, 1]/pair["q"][:, 0],
            "loss": .01*pair["stock"][:, 0]/pair["q"][:, 0],
            "logspot": logp, "logbasis": np.log(pair["forward"][:, 1]/pair["spot"][:, 1]),
        }
        cal[:, 0] = logp - np.log(pair["spot"][:, 0])
        for k, a in fields.items():
            cal[:, 4+len(src.trace.FIELDS)+src.trace.MEASURES.index(k)] = a
        src._compare(pair, q.reshape(1,8), cal)
        with self.assertRaisesRegex(ValueError, "#817"):
            src._compare(pair, q[::-1].reshape(1,8), cal)
        with self.assertRaisesRegex(ValueError, "#656"):
            src._compare(pair, q.reshape(1,8), cal[::-1])


if __name__ == "__main__":
    unittest.main()
