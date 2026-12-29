"""#829 fixed-code revaluation losses on the original D calendar."""
from collections import Counter
from pathlib import Path

import numpy as np

from .dispatch_v2_calendar_loss import DATES


ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "references/lc_evidence_dispatch_industry_reprice_20261229.json"
FILES = [
    REG,
    ROOT / "references/lc_evidence_dispatch_industry_futures_20261229.json",
    ROOT / "scripts/lc_evidence/dispatch_industry_strip.py",
    ROOT / "scripts/lc_evidence/dispatch_v2_calendar_loss.py",
    Path(__file__).resolve(),
]
EPS = 1e-10
MARKS = ("close", "settle")
FIRST = 8
WINDOWS = {
    "all_22": DATES,
    "last_14": DATES[FIRST:],
    "through_2025_09": tuple(day for day in DATES if day <= "2025-09"),
    "after_2025_09": tuple(day for day in DATES if day > "2025-09"),
}


def _prior_month(day):
    year, month = map(int, day.split("-"))
    return f"{year - (month == 1):04d}-{(month - 2) % 12 + 1:02d}"


def _centred(predicted, observed):
    p, o = predicted - predicted.mean(), observed - observed.mean()
    return {
        "squared_mean_error": float((predicted.mean() - observed.mean())**2),
        "prediction_variance": float(np.mean(p**2)),
        "observed_variance": float(np.mean(o**2)),
        "covariance": float(np.mean(p * o)),
        "centered_mse": float(np.mean((p - o)**2)),
    }


def _signed(predicted, observed):
    pred_sign = (predicted > EPS).astype(int) - (predicted < -EPS).astype(int)
    truth_sign = (observed > EPS).astype(int) - (observed < -EPS).astype(int)
    product = pred_sign * truth_sign
    return dict(same=int(np.count_nonzero(product > 0)),
                opposite=int(np.count_nonzero(product < 0)),
                flat=int(np.count_nonzero(product == 0)))


def _wins(first, second):
    gain = second - first
    return dict(wins=int(np.count_nonzero(gain > EPS)),
                losses=int(np.count_nonzero(gain < -EPS)),
                ties=int(np.count_nonzero(np.abs(gain) <= EPS)))


def _crps(support, truth):
    sample = np.sort(np.asarray(support, dtype=float).ravel())
    n = len(sample)
    ranks = 2 * np.arange(n) + 1 - n
    return float(np.mean(np.abs(sample - truth)) - (ranks @ (sample - truth)) / n**2)


def _model(dates, parents, model):
    out = {}
    for day in dates:
        book = parents[day]
        opened, changes = (np.asarray(book[name], dtype=float) for name in ("a", "u"))
        n = 64 if day == "2026-03" else 8
        if opened.shape != (n,) or changes.shape != (n, 8):
            raise ValueError(f"#829 invalid predecessor address count for {day}")
        old = float(model[day])
        if not (np.isfinite(opened).all() and np.isfinite(changes).all() and np.isfinite(old)):
            raise ValueError(f"#829 nonfinite model quote for {day}")
        mean_open = float(opened.mean())
        mean_change = float(changes.mean())
        identity = max(abs(old - np.mean(opened[:, None] + changes)),
                       abs(old - (mean_open + mean_change)))
        if identity > EPS:
            raise ValueError(f"#829 monthly terminal model identity failed for {day}")
        within = float(changes.var(axis=1).mean())
        between = float(changes.mean(axis=1).var())
        variance = float(changes.var())
        if abs(variance - within - between) > EPS:
            raise ValueError(f"#829 monthly variance identity failed for {day}")
        out[day] = dict(opened=mean_open, change=mean_change, old=old, identity=float(identity),
                        n=n, branches=changes, within=within, between=between, variance=variance)
    return out


def _observations(dates, curves):
    rows = {}
    required_fields = ("S", "A", "expanding")
    for row in curves:
        key = row["target"]
        if key in rows:
            raise ValueError(f"#829 duplicate market quote pair ending {key}")
        rows[key] = row
    retained, errors = {}, {}
    for day in dates:
        if day not in rows:
            errors[day] = ["missing_pair"]
            continue
        row = rows[day]
        if row["origin"] != _prior_month(day):
            raise ValueError(f"#829 market quote pair ending {day} joined over a calendar gap")
        values = {key: row["prediction"].get(key) for key in required_fields}
        values["target"] = row.get("actual")
        absent = [key for key, value in values.items() if value is None or not np.isfinite(value)]
        if absent or row["omitted"]:
            errors[day] = sorted(set(absent).union(row["omitted"]))
            continue
        actual_change = float(values["target"] - values["A"])
        if row.get("u") is None or not np.isfinite(row["u"]) or abs(row["u"] - actual_change) > EPS:
            raise ValueError(f"#829 observed same-code quote identity failed for {day}")
        retained[day] = dict(origin=row["origin"], actual_change=actual_change,
                             **{k: float(v) for k, v in values.items()})
    return retained, errors


def _joint(book, market, template):
    actual, a = market["actual_change"], market["A"]
    forecasts = {
        "model_change": book["change"],
        "no_change": 0.0,
        "previous_natural": market["S"] - a,
        "zero_terminal_spread": -a,
        "expanding": market["expanding"] - a,
        "original_model": book["old"] - a,
        "model_opening_only": book["opened"] - a,
    }
    losses = {name: abs(pred - actual) for name, pred in forecasts.items()}
    x = book["branches"]
    lo, hi = x.min(axis=1), x.max(axis=1)
    distance = np.abs(x - actual)
    matched = distance <= EPS
    in_parent = (lo - EPS <= actual) & (actual <= hi + EPS)
    distribution = {"mixture": _crps(x, actual), "point_zero": losses["no_change"],
                    "point_mean": losses["model_change"]}
    if template is not None:
        distribution["historical_first_eight"] = _crps(template, actual)
    return dict(
        **market,
        forecasts=forecasts,
        absolute=losses,
        crps=distribution,
        model_opening_gap=book["opened"] - a,
        revaluation_gap=book["change"] - actual,
        original_gap=book["old"] - market["target"],
        model_variance={k: book[k] for k in ("within", "between", "variance")},
        support=dict(
            global_interval=[float(lo.min()), float(hi.max())],
            global_contains=bool(lo.min() - EPS <= actual <= hi.max() + EPS),
            parents_in_range=int(in_parent.sum()),
            matched_addresses=int(matched.sum()),
            nearest_distance=float(distance.min()),
            classification=("discrete" if matched.any() else
                            "between_nodes" if in_parent.any() else "outside_parent_intervals"),
        ),
    )


def _component(opening, revaluation, original, actual, point):
    if np.max(np.abs(original - opening - revaluation)) > EPS:
        raise ValueError("#829 historical terminal error does not reconcile")
    opening_mse = float(np.mean(opening**2))
    repricing_mse = float(np.mean(revaluation**2))
    cross = float(2 * np.mean(opening * revaluation))
    return {
        "mean_opening_gap": float(opening.mean()),
        "mean_revaluation_gap": float(revaluation.mean()),
        "mean_original_gap": float(original.mean()),
        "opening_squared": opening_mse,
        "revaluation_squared": repricing_mse,
        "twice_cross": cross,
        "original_mse_identity_error": abs(float(np.mean(original**2)) - opening_mse - repricing_mse - cross),
        "twice_real_times_predicted_revaluation": float(2 * np.mean(actual * point)),
        "predicted_revaluation_squared": float(np.mean(point**2)),
    }


def _score(rows, expected, use_template, template_available):
    if not rows:
        return dict(n=0, expected=expected, point={}, crps={}, differences={}, passed={})
    actual = np.array([v["actual_change"] for v in rows])
    target = np.array([v["target"] for v in rows])
    a = np.array([v["A"] for v in rows])
    point = {}
    point_names = tuple(rows[0]["forecasts"])
    for name in point_names:
        pred = np.array([v["forecasts"][name] for v in rows])
        absolute = np.array([v["absolute"][name] for v in rows])
        point[name] = dict(
            mse=float(np.mean(absolute**2)), mae=float(absolute.mean()),
            direction=_signed(pred, actual), terminal_direction=_signed(pred + a, target),
            wins_model=_wins(np.array([v["absolute"]["model_change"] for v in rows]), absolute),
            centered=_centred(pred, actual), centered_terminal=_centred(pred + a, target),
        )
    mixtures = np.array([v["crps"]["mixture"] for v in rows])
    distribution_names = ["mixture", "point_zero", "point_mean"]
    if use_template and template_available:
        distribution_names.append("historical_first_eight")
    crps = {}
    for name in distribution_names:
        losses = np.array([v["crps"][name] for v in rows])
        crps[name] = dict(mean=float(np.mean(losses)), wins_mixture=_wins(mixtures, losses))
    differences = {
        "point_mse_vs_zero": point["model_change"]["mse"] - point["no_change"]["mse"],
        "point_mae_vs_zero": point["model_change"]["mae"] - point["no_change"]["mae"],
        **{f"crps_vs_{name}": crps["mixture"]["mean"] - crps[name]["mean"]
           for name in distribution_names[1:]},
    }
    complete = len(rows) == expected
    decomposition = _component(
        *(np.asarray([r[k] for r in rows]) for k in ("model_opening_gap", "revaluation_gap", "original_gap")),
        actual, np.asarray([r["forecasts"]["model_change"] for r in rows]),
    )
    support = [r["support"] for r in rows]
    return dict(
        n=len(rows), expected=expected, point=point, crps=crps, differences=differences,
        passed={k: complete and d < -EPS for k, d in differences.items()},
        decomposition=decomposition,
        model_variance={k: float(np.mean([r["model_variance"][k] for r in rows]))
                        for k in ("within", "between", "variance")},
        cross_month_model_mean_variance=point["model_change"]["centered"]["prediction_variance"],
        support=dict(
            counts={k: sum(s["classification"] == k for s in support)
                    for k in ("discrete", "between_nodes", "outside_parent_intervals")},
            global_interval_contains=sum(s["global_contains"] for s in support),
            max_nearest_branch_distance=max(s["nearest_distance"] for s in support),
        ),
    )


def _panel(window, joined, errors, use_template, has_template):
    def score(kept):
        return _score([joined[day] for day in kept if day in joined],
                      len(kept), use_template, has_template)

    result = score(window)
    endpoints = sorted(set(window).union(_prior_month(day) for day in window))
    checks, detail = {}, {}
    for endpoint in endpoints:
        kept = [day for day in window if endpoint not in (_prior_month(day), day)]
        checks[endpoint] = score(kept)
        detail[endpoint] = {
            "removed_targets": [day for day in window if day not in kept],
            "n": checks[endpoint]["n"],
            "expected": len(kept),
            "differences": checks[endpoint]["differences"],
            "passed": checks[endpoint]["passed"],
        }
    criteria = ["point_mse_vs_zero", "point_mae_vs_zero", "crps_vs_point_zero", "crps_vs_point_mean"]
    if use_template:
        criteria.append("crps_vs_historical_first_eight")
    gates = {}
    for key in criteria:
        changes = [c["differences"][key] for c in checks.values() if key in c["differences"]]
        failures = sum(not c["passed"].get(key, False) for c in checks.values())
        original = result["passed"].get(key, False)
        gates[key] = {
            "original": original,
            "deletion_failures": failures,
            "deletion_range": [min(changes), max(changes)] if changes else None,
            "passed": original and failures == 0,
        }
    result.update(
        coverage=dict(omitted=len(window) - result["n"],
                      reasons=dict(sorted(Counter(reason for day in window
                                                  for reason in errors.get(day, ())).items())),
                      historical_template_n=sum(day in joined for day in DATES[:FIRST])
                      if use_template else None),
        deletion_count=len(checks),
        gates=gates,
    )
    return detail, result


def evaluate(dates, parents, curves, model):
    """Return dated private details and a JSON-native public aggregate."""
    dates = tuple(dates)
    if dates != DATES:
        raise ValueError("#829 requires the original #819 scoring months")
    book = _model(dates, parents, model)
    public, details = {}, {}
    for mark in MARKS:
        market, errors = _observations(dates, curves[mark])
        has_template = all(day in market for day in dates[:FIRST])
        template = [market[day]["actual_change"] for day in dates[:FIRST]] if has_template else None
        joined = {day: _joint(book[day], row, template) for day, row in market.items()}
        panels = {
            label: _panel(window, joined, errors, label == "last_14", has_template)
            for label, window in WINDOWS.items()
        }
        public[mark] = {label: result for label, (_, result) in panels.items()}
        details[mark] = dict(
            rows=joined,
            missing=errors,
            deletions={label: deletion for label, (deletion, _) in panels.items()},
        )
    primary = [panels[label]["gates"] for panels in public.values()
               for label in ("all_22", "last_14")]
    point_passed = all(gate[name]["passed"] for gate in primary
                       for name in ("point_mse_vs_zero", "point_mae_vs_zero"))
    distribution_passed = all(item["passed"] for gate in primary for name, item in gate.items()
                              if name.startswith("crps_"))
    layers = {}
    for parent_layer in (0, 1):
        subset = [row for row in book.values() if (row["n"] == 64) == (parent_layer == 1)]
        layers[str(parent_layer)] = dict(months=len(subset), parents=sum(r["n"] for r in subset),
                                         physical_addresses=sum(r["n"] * 8 for r in subset))
    summary = dict(
        marks=public, parent_layers=layers,
        model_mean_identity_max=max(row["identity"] for row in book.values()),
        point_passed=point_passed, distribution_passed=distribution_passed,
        passed=point_passed and distribution_passed,
        retrospective=True, sign_duplicates_scored=False,
    )
    return details, summary
