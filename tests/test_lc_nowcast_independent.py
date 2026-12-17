"""Reconstruct first-vintage rolling forecasts using centered QR, without the nowcast builder."""
import hashlib
import json
import unittest
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["quote", "price", "regression", "controls", "month"]
FIELDS = ["actual", "base", "plus", "n_train"]
OPTIONS = (("10th", "30d"), ("close", "settle"), ("ols", "ridge"), ("basic", "calendar"))


def _require(test, message):
    if not test:
        raise ValueError(message)


def _frames(home):
    manifest = Path(__file__).resolve().parents[1] / "docs/validation/lc_evidence_phase1_20261217.json"
    hashes = json.loads(manifest.read_text(encoding="utf8"))["local_sha256"]

    def read(name):
        path = Path(home) / "第一阶段交付_20261217" / (name+".csv")
        _require(hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name], name+" fingerprint")
        return pd.read_csv(path, float_precision="round_trip")

    targets, prev, prices = map(read, ("首报目标", "已发布前值", "合约配对"))
    calendar = pd.period_range("2023-12", "2025-08", freq="M")
    months = calendar.astype(str).tolist()
    for frame in (targets, prev):
        _require(frame.month.tolist() == months, "First-release calendar")
    _require(prev.previous.tolist() == (calendar-1).astype(str).tolist(), "Prior month")
    _require(prev.prior_stamp.tolist()[1:] == targets.published_at.tolist()[:-1], "Prior release dates")
    np.testing.assert_array_equal(prev.prior_mom_pct[1:], targets.first_mom_pct[:-1])
    _require(set(prices.method) == set(OPTIONS[0]), "Quote method")
    panels = {}
    for method in OPTIONS[0]:
        pairs = prices.loc[prices.method == method].reset_index(drop=True)
        _require(pairs.month.tolist() == months, "Pairs calendar")
        _require(pairs.contract.tolist() == (calendar+1).strftime("LC%y%m").tolist(), "Next contract")
        ok = pairs.status.eq("matched")
        _require(pairs.month[~ok].tolist() == (["2024-02"] if method == "30d" else []), "Missing quote")
        cols = ["date", "spot", "close", "settle"]
        _require(pairs.loc[~ok, cols].isna().all().all(), "Unexpected fill")
        _require((pairs.loc[ok, cols[1:]] > 0).all().all(), "Nonpositive price")
        day = pd.to_datetime(pairs.date)
        release = pd.to_datetime(targets.published_at)
        decision = day + pd.Timedelta(days=1)
        _require((pd.to_datetime(prev.prior_stamp)[ok] < day[ok]).all(), "Prior release not yet known")
        _require((release[ok].dt.normalize() > decision[ok]).all(), "Target already observed")
        panels[method] = pd.DataFrame(dict(
            month=months, previous=prev.previous, actual=targets.first_mom_pct,
            prior=prev.prior_mom_pct, spot=np.log(pairs.spot),
            calendar=np.log(calendar.days_in_month / (calendar-1).days_in_month),
            close=np.log(pairs.close)-np.log(pairs.spot), settle=np.log(pairs.settle)-np.log(pairs.spot),
            release=release, decision=decision, available=ok,
        ))
    return panels


def _estimate(train, test, target, ridge):
    """Center for a free intercept. Solve with QR on observations and optional penalty rows."""
    _require(len(train) >= 6, "Insufficient training data")
    location, scale = train.mean(axis=0), train.std(axis=0)
    _require(np.isfinite(scale).all() and np.all(scale > 0), "No predictor variation")
    matrix = (train-location)/scale
    n = matrix.shape[1]
    _require(np.linalg.matrix_rank(matrix) == n, "Rank deficient design")
    centered = target-target.mean()
    if ridge:
        matrix = np.vstack([matrix, np.eye(n)])
        centered = np.r_[centered, np.zeros(n)]
    q, r = np.linalg.qr(matrix, mode="reduced")
    coef = np.linalg.solve(r, q.T @ centered)
    return target.mean() + ((test-location)/scale) @ coef


def _run(frame, quote, price, regression, controls, omitted=None, initial=9):
    cols = ["prior", "spot"] + (["calendar"] if controls == "calendar" else []) + [price]
    predictors = frame[cols].to_numpy()
    target = frame.actual.to_numpy()
    use = frame.available.to_numpy(copy=True)
    if omitted is not None:
        use &= ((frame.month != omitted) & (frame.previous != omitted)).to_numpy()
    for t in range(initial, len(frame)):
        if not use[t]:
            continue
        past = (np.arange(len(frame)) < t) & use & (frame.release < frame.decision.iloc[t]).to_numpy()
        predictions = [_estimate(predictors[past, :k], predictors[t, :k], target[past], regression == "ridge")
                       for k in (-1, None)]
        yield dict(quote=quote, price=price, regression=regression, controls=controls,
                   month=frame.month.iloc[t], n_train=int(past.sum()), actual=target[t],
                   base=predictions[0], plus=predictions[1])


def _compare(expected, actual):
    """Every calendar/arm pair appears once, even when several scoring windows overlap."""
    def keyed(frame):
        part = frame.set_index(KEY)
        _require(part.index.is_unique, "Repeated month within a forecast specification")
        return part[FIELDS].sort_index()

    expected, actual = keyed(expected), keyed(actual)
    pd.testing.assert_index_equal(expected.index, actual.index, exact=False)
    np.testing.assert_array_equal(expected.n_train, actual.n_train)
    for field in ("actual", "base", "plus"):
        x, y = expected[field].to_numpy(), actual[field].to_numpy()
        _require(np.isfinite(y).all() and np.isfinite(x).all(), f"{field}: missing or non-finite value")
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-10, err_msg=field)
    return len(expected)


def verify_private(home: Path, out: Path):
    """Compare all 16 x 12 forecasts to a private ledger, without materializing additional files."""
    frames = _frames(home)
    expected = pd.DataFrame([row for setting in product(*OPTIONS)
                             for row in _run(frames[setting[0]], *setting)])
    _require(len(expected) == 16*12, "Unexpected factor/calendar coverage")
    actual = pd.read_csv(Path(out) / "逐月判断.csv", float_precision="round_trip", usecols=KEY+FIELDS)
    return _compare(expected, actual)


class IndependentRollingTests(unittest.TestCase):
    def test_intercept_unpenalized_training_only(self):
        x = np.arange(1., 7.).reshape(-1, 1)
        y = 2*x[:, 0] + 5
        forecast = np.array([10.])
        self.assertAlmostEqual(_estimate(x, forecast, y, False), 25.)
        self.assertAlmostEqual(_estimate(x, forecast, y, True), 12. + 13.*6/7)
        with self.assertRaises(ValueError):
            _estimate(np.c_[x, 2*x], np.ones(2), y, True)
        with self.assertRaises(ValueError):
            _estimate(x[:5], forecast, y[:5], False)

    def test_calendar_kept_when_quote_missing(self):
        t = np.arange(12)
        labels = pd.period_range("2000-01", periods=len(t), freq="M")
        frame = pd.DataFrame(dict(month=labels.astype(str), previous=(labels-1).astype(str),
                                  prior=t**2, spot=t, close=t**3, actual=t**4,
                                  available=t != 2, release=labels.to_timestamp()+pd.Timedelta(days=21),
                                  decision=labels.to_timestamp()+pd.Timedelta(days=12)))
        # March has no quote. September's first release arrives too late for October's cutoff.
        frame.loc[8, "release"] = pd.Timestamp("2000-10-15")
        setting = ("30d", "close", "ols", "basic")
        rows = list(_run(frame, *setting))
        self.assertEqual([r["month"] for r in rows], ["2000-10", "2000-11", "2000-12"])
        self.assertEqual([r["n_train"] for r in rows], [7, 9, 10])
        dropped = list(_run(frame, *setting, omitted="2000-10"))
        self.assertEqual([(r["month"], r["n_train"]) for r in dropped], [("2000-12", 8)])

    def test_unique_keys_and_forecasts(self):
        ref = pd.DataFrame([["10th", "close", "ols", "basic", "2001-12", 0., 1., -2., 12]],
                           columns=KEY+FIELDS)
        self.assertEqual(_compare(ref, ref), 1)
        with self.assertRaises(ValueError):
            _compare(ref, pd.concat([ref, ref]))
        with self.assertRaises(AssertionError):
            _compare(ref, ref.assign(plus=-1.95))
        with self.assertRaises(AssertionError):
            _compare(ref, ref.assign(n_train=13))


if __name__ == "__main__":
    unittest.main()
