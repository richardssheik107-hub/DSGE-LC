"""#657. Same-date quote replacement and signed first-report SMM output growth."""

from datetime import date, timedelta
from decimal import Decimal
from math import isclose, isfinite, log, log1p
from pathlib import Path

import numpy as np

from . import dispatch_round_inputs as rounding
from .record import ROOT, VERIFY, mapped, months, read, require, rows


REG = ROOT / "references/lc_evidence_dispatch_quote_pairs_20261228.json"
CURVE = VERIFY / "lc_evidence_live_curve_20261225.json"
OUTLOOK = VERIFY / "lc_evidence_outlook_20261220.json"
FILES = [*rounding.FILES, REG, CURVE, OUTLOOK, Path(__file__).resolve()]


def _roster(window):
    targets = tuple(month for month in months(window["start"], window["end"])
                    if month not in window["exclude"])
    require(len(targets) == window["count"], "Fixed comparison calendar")
    return targets


DESIGN = read(REG)
DATES = _roster(DESIGN["full_calendar"])
SMM_DATES = _roster(DESIGN["smm_calendar"])
require(DESIGN["id"] == 657 and len(DATES) == 22 and len(SMM_DATES) == 13
        and SMM_DATES == DATES[:13], "Registered paired comparison support")


def _previous(month):
    return (date.fromisoformat(month + "-01") - timedelta(days=1)).isoformat()[:7]


def _next_contract(month):
    following = date.fromisoformat(month + "-01") + timedelta(days=31)
    return f"LC{following.year % 100:02d}{following.month:02d}"


def _signed(path, certificate):
    return rows(path, read(certificate)["local_sha256"][path.name])


def _row(table, month, source):
    require(month in table, f"{source} missing for registered input month {month}")
    return table[month]


def _positive(row, field):
    raw = row.get(field)
    require(raw, f"Missing {field} in signed quote row")
    value = float(raw)
    require(isfinite(value) and value > 0, f"Invalid {field} in signed quote row")
    return value


def _same(value, other):
    return isclose(value, other, rel_tol=0, abs_tol=1.e-11)


def _bar(month, quote, market):
    day = date.fromisoformat(quote["day"])
    require(day.isoformat()[:7] == month and quote["rank"] == market["rank"] == "10"
            and quote["day"] == market["day"]
            and quote["code1"] == market["contract"] == _next_contract(month),
            "Same tenth trading day and next-calendar-month contract")
    spot = _positive(quote, "spot")
    wind = _positive(quote, "wind")
    cpi = _positive(quote, "cpi")
    future = _positive(quote, "close1")
    require(all(_same(value, _positive(market, field))
                for value, field in ((spot, "spot"), (cpi, "cpi"), (future, "close"))),
            "Signed strip and baseline market bar must agree")
    return day, spot, wind, cpi, future


def _quoted(prior_bar, current_bar, signed_price, signed_basis):
    _, old_spot, old_wind, old_cpi, _ = prior_bar
    _, spot, wind, cpi, future = current_bar
    inflation = log(cpi / old_cpi)
    require(_same(signed_price, log(spot / old_spot) - inflation)
            and _same(signed_basis, log(future / spot)), "Baseline spot and basis reconciliation")
    previous_gap, current_gap = log(old_wind / old_spot), log(wind / spot)
    new_price = signed_price + (current_gap - previous_gap)
    new_basis = signed_basis - current_gap
    require(_same(new_price, log(wind / old_wind) - inflation)
            and _same(new_basis, log(future / wind)), "Paired Wind spot and basis reconciliation")
    return new_price, new_basis


def _date(value):
    return date.fromisoformat(value[:10])


def _actual_exists(item):
    return all(item.get(field) for field in
               ("actual_pct", "half_pp", "release", "actual_sha256", "actual_url"))


def _smm_change(prior, current, bar_date):
    require(_actual_exists(prior) and _actual_exists(current), "Missing signed SMM first report")
    require(_date(prior["release"]) < bar_date < _date(current["release"]),
            "Previous SMM actual before quote day and current actual after quote day")
    change, half = (Decimal(current[field]) for field in ("actual_pct", "half_pp"))
    require(change.is_finite() and half.is_finite() and half > 0 and change - half > -100,
            "Positive display half-step and valid SMM log change interval")
    values = (change, change - half, change + half)
    return tuple(log1p(float(value / 100)) for value in values)


def load(base: Path, edition: str) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[float, float, float]]]:
    """Return ordered baseline and paired-Wind truth, plus the SMM first-report subset.

    base is the authorized delivery workspace, with the signed inputs relative to
    its parent. Matrices use DATES and the #608 columns P, Q, change in log I, B.
    The SMM dict uses SMM_DATES and contains center, low and high in logs.
    """
    require(edition in ("A", "B"), "Signed editions only")
    study = Path(base).parent
    plans, market = rounding.signed.sources(study, edition)
    levels = rounding.levels(study, edition, DATES)
    strip = _signed(study / "实据校核_20261225" / ("曲线" + edition) / "strip.csv", CURVE)
    quotes = mapped([row for row in strip if row["rank"] == "10"], "month")
    clock = mapped(_signed(study / "生产决策_20261220/产量预期/核算/clock.csv", OUTLOOK), "month")

    baseline, alternate, smm = [], [], {}
    for month in DATES:
        previous = _previous(month)
        old = _row(quotes, previous, "Signed quote strip")
        new = _row(quotes, month, "Signed quote strip")
        old_market = _row(market, previous, "Signed baseline market")
        current = _row(market, month, "Signed baseline market")
        prior_bar = _bar(previous, old, old_market)
        current_bar = _bar(month, new, current)
        require(old["code2"] == new["code1"] and old["code1"] == new["code0"],
                "Adjacent strips identify the same delivery contracts")
        day = current_bar[0]
        plan = _row(plans, month, "Signed steel output")
        require(plan["direct"] == "1"
                and prior_bar[0] < _date(plan["forecast"]) < day < _date(plan["release"]),
                "Steel forecast between quote days and target actual after quote day")
        require(_date(current["published"]).isoformat()[:7] > month,
                "Target steel factory stock must retain its subsequent release")

        price, basis = float(current["dp"]), float(current["basis"])
        new_price, new_basis = _quoted(prior_bar, current_bar, price, basis)
        old_q, _, q, _, old_i, _, inventory, _ = levels[month]
        growth, stock = np.log(q / old_q), np.log(inventory / old_i)
        require(_same(stock, float(current["di"])), "Baseline factory stock reconciliation")
        baseline.append((price, growth, stock, basis))
        alternate.append((new_price, growth, stock, new_basis))

        current_smm = clock.get(month, {})
        previous_smm = clock.get(previous, {})
        observed_smm = _actual_exists(previous_smm) and _actual_exists(current_smm)
        require(observed_smm == (month in SMM_DATES), f"SMM first-report support differs for {month}")
        if observed_smm:
            smm[month] = _smm_change(previous_smm, current_smm, day)
    return np.asarray(baseline), np.asarray(alternate), smm
