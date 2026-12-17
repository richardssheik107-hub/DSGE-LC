"""Independent replay from the phase-one and monthly proxy level tables, without importing the dispatch builders."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

AUDITS = Path(__file__).resolve().parents[2] / "docs/validation"
DATES = pd.period_range("2022-11", "2025-09", freq="M")
BILLS = ("sichuan5", "national5", "alternative5", "last_friday5")
OUT = ("Q", "U")
ROUTES = (*OUT, "per_day", "total", "mica", "salt", "tonnes")
LAGS = range(4)


def _source(path, receipt):
    proof = json.loads((AUDITS / receipt).read_text(encoding="utf-8-sig"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != proof["local_sha256"][path.name]:
        raise ValueError(f"{path.name}: phase-one fingerprint mismatch")
    df = pd.read_csv(path, float_precision="round_trip")
    if df.pop("month").tolist() != DATES.astype(str).tolist():
        raise ValueError(f"{path.name}: expected one row per calendar month in order")
    return df


def _rebuild(home):
    a = _source(home / "第一阶段交付_20261217/联合观察.csv", "lc_evidence_phase1_20261217.json")
    c = _source(home / "实证准备_20261216/01_投入成本/五项水平.csv", "lc_evidence_cost_20261216.json")
    np.testing.assert_allclose(a.cpi, c.cpi, rtol=1e-13)
    core = c.ore + c.naoh + c.local_acid + c.ash
    nominal = pd.DataFrame(dict(
        sichuan5=core + c.flat, national5=c.ore + c.naoh + c.acid + c.ash + c.flat,
        alternative5=core + c.flat_alt, last_friday5=c.ore + c.naoh + c.local_acid + c.ash_last + c.flat,
        sichuan4=core, ore=c.ore, spot=a.monthly_spot, other=c.naoh + c.local_acid + c.ash + c.flat,
    ))
    for col in (*BILLS, "sichuan4"):
        np.testing.assert_allclose(nominal[col], c[col], rtol=1e-13)
    real = nominal.div(c.cpi, axis=0)
    np.testing.assert_allclose(real.sichuan5, a.real_cost, rtol=1e-13)
    levels = pd.DataFrame(dict(Q=a.sc_t, U=a.sc_pct, total=a.paired_t, mica=a.mica_t, salt=a.salt_t,
                               per_day=a.sc_t / DATES.days_in_month, others=a.paired_t - a.sc_t))
    changes = np.log(pd.concat([real, levels], axis=1)).diff()
    changes["tonnes"] = a.sc_t.diff()
    for col in ("total", "others"):
        changes["relative_" + col] = changes.Q - changes[col]
    gap = -real[list(BILLS)].sub(real.spot, axis=0) / 10000
    changes["spread"] = gap.sichuan5.diff()
    for col, field in zip(("price", "bill", "ore", "other"), ("spot", "sichuan5", "ore", "other")):
        changes["delta_" + col] = (real[field].diff() / 10000).where(changes.spread.notna())
    for name, source in (("Q", a.Q_log), ("U", a.U_log), ("sichuan5", a.dlog_cost)):
        np.testing.assert_allclose(changes[name], source, atol=1e-12, rtol=1e-12)
    return a, changes, gap.diff()


def _partial(x, y, price):
    design = np.column_stack([np.ones(len(x)), price])
    inputs = np.column_stack([x, y])
    return (inputs - design @ np.linalg.lstsq(design, inputs, rcond=None)[0]).T


def _sign(x):
    return np.where(np.abs(x) <= 1e-12, 0, np.sign(x))


def _r(x, y):
    return np.corrcoef(x, y)[0, 1]


def _stats(x, y):
    slope = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0][1]
    signs = _sign(x) * _sign(y)
    return dict(n=len(x), r=_r(x, y), slope=slope, rho=_r(rankdata(x), rankdata(y)),
                same=sum(signs > 0), opposite=sum(signs < 0), zero=sum(signs == 0))


def _compare(out, filename, keys, rows):
    expected = pd.DataFrame(rows)
    actual = pd.read_csv(out / filename, float_precision="round_trip", keep_default_na=False, na_values=[""])
    if set(actual) != set(expected):
        raise ValueError(f"{filename}: columns differ")
    def ordered(df):
        indexed = df.set_index(keys)
        if not indexed.index.is_unique:
            raise ValueError(f"{filename}: duplicate keys")
        return indexed.sort_index()
    expected, actual = ordered(expected), ordered(actual)
    pd.testing.assert_frame_equal(expected, actual[expected.columns], check_dtype=False, check_exact=False,
                                  atol=1e-10, rtol=1e-10, obj=filename)
    return len(expected)


def _diagnostics(check, v, a, main, contrasts, deletions):
    # OLS maps the vector of log levels linearly into the fitted slope. Use a single
    # difference matrix with one column per source month, preserving shared endpoints.
    delta = np.diff(np.eye(len(a)), axis=0)[main-1]
    used = (delta != 0).any(axis=0)
    util = a.sc_pct.to_numpy()[used]
    low, high = np.log(util - 0.5), np.log(util + 0.5)
    bounds = []
    for signal, k in product(("sichuan5", "spread"), LAGS):
        design = np.column_stack([np.ones(len(main)), v[signal][main-k]])
        weights = np.linalg.pinv(design)[1] @ delta[:, used]
        midpoint = weights @ ((high + low) / 2)
        radius = abs(weights) @ ((high - low) / 2)
        bounds.append(dict(signal=signal, lag=k, slope=weights @ np.log(util),
                           low=midpoint-radius, high=midpoint+radius))
    check("rounding", "signal lag", bounds)

    drops = pd.DataFrame(deletions)
    stability = []
    keys = ["family", "outcome", "signal", "lag"]
    for key, group in drops.groupby(keys):
        lo, hi = group.loc[group.r.idxmin()], group.loc[group.r.idxmax()]
        stability.append(dict(zip(keys, key), n_fits=len(group), min_r=lo.r, min_removed=lo.removed,
                              max_r=hi.r, max_removed=hi.removed, min_n=group.n.min()))
    check("stability", "family outcome signal lag", stability)

    ranks = []

    def winner(spec, y, group, metric="r"):
        ordered = group.set_index("lag")[metric].sort_values()
        unique = ordered.iloc[0] < -1e-12 and ordered.iloc[1] - ordered.iloc[0] > 1e-12
        ranks.append(dict(spec=spec, outcome=y, metric=metric, lag=ordered.index[0] if unique else np.nan))

    for (spec, y, signal), group in pd.DataFrame(contrasts).groupby(["spec", "outcome", "signal"]):
        if spec == "base" and y in (*OUT, "per_day") and signal in BILLS:
            winner(signal, y, group)
            winner(signal, y, group, "rho")
        if spec.startswith(("exclude_", "omit_run_")) and signal == "sichuan5":
            winner(spec, y, group)
    single = drops[(drops.family == "outcome") & (drops.signal == "sichuan5")]
    for (month, y), group in single.groupby(["removed", "outcome"]):
        winner(month, y, group)
    check("rank_checks", "spec outcome metric", ranks)


def _expansion(check, out, a, d, main):
    """Rebuild the second calendar exclusively from levels, never from exported changes."""
    proxy = pd.read_csv(out / "成本代理覆盖.csv", float_precision="round_trip")
    if proxy.month.tolist() != DATES.astype(str).tolist():
        raise ValueError("成本代理覆盖.csv: calendar mismatch")
    for col, original in (("cpi", a.cpi), ("full_spot", a.monthly_spot),
                          ("full_ore", a.ore), ("full_five", a.cost)):
        np.testing.assert_allclose(proxy[col], original, rtol=1e-11)
    real = proxy[["full_book", "full_ore", "full_spot"]].div(a.cpi, axis=0)
    if not (np.isfinite(real) & (real > 0)).all().all():
        raise ValueError("Expected complete positive full-month prices")
    series = np.log(real).diff()
    series["spot_less_book"] = ((real.full_spot - real.full_book) / 10000).diff()
    ycols = ["Q", "U", "per_day", "relative_total"]
    complete = d[ycols].notna().all(axis=1)
    valid = series.notna().all(axis=1)
    balanced = complete & valid.rolling(4).sum().eq(4)
    inside = balanced.index.isin(main)
    if not balanced[inside].all() or not np.array_equal(inside, proxy.in_common_17):
        raise ValueError("Inconsistent primary sample")
    masks = dict(primary17=inside, outside17=balanced & ~inside, balanced=balanced,
                 jan_may=balanced & (DATES.month <= 5), jun_dec=balanced & (DATES.month >= 6),
                 single_lag1=complete & valid.shift(1, fill_value=False))
    for yr in DATES.year[balanced].unique():
        masks[f"exclude_{yr}"] = balanced & (DATES.year != yr)
    changes = pd.concat([d[ycols], series], axis=1)
    check("扩窗分组", "month", changes.assign(month=proxy.month, **masks))

    fits, covariances = [], []
    for group, mask in masks.items():
        ids = np.flatnonzero(mask)
        for signal, y, k in product(series, ycols, [1] if group == "single_lag1" else LAGS):
            x, z = series[signal].to_numpy()[ids-k], d[y].to_numpy()[ids]
            fits.append(dict(group=group, signal=signal, outcome=y, lag=k, **_stats(x, z)))
            if group == "balanced" and signal in ("full_book", "spot_less_book") and y in OUT:
                # Between-group covariance from group means projected onto the original rows.
                pair = pd.DataFrame({"x": x, "z": z})
                means = pair.groupby(inside[ids]).transform("mean")
                residual = pair - means
                cross = residual.x * residual.z
                covariances.append(dict(signal=signal, outcome=y, lag=k, total=np.cov(x, z, ddof=0)[0, 1],
                                        within17=cross.where(inside[ids], 0).mean(),
                                        within_other=cross.where(~inside[ids], 0).mean(),
                                        between=np.cov(means.T, ddof=0)[0, 1]))
    check("扩窗对照", "group signal outcome lag", fits)
    check("组内与组间", "signal outcome lag", covariances)


def verify(home: Path, out: Path):
    """Return row counts for independently checked tables. Raise on any discrepancy."""
    a, d, gap = _rebuild(home)
    v = {k: d[k].to_numpy() for k in d}
    labels = DATES.astype(str).to_numpy()
    eligible = d.Q.notna() & d.U.notna()
    switch = a.report.ne(a.report.shift()) & eligible
    exact = {k: eligible & d.sichuan5.shift(k).notna() for k in LAGS}
    nested = {k: eligible & d.sichuan5.rolling(k+1).count().eq(k+1) for k in LAGS}
    main = np.flatnonzero(nested[3])
    counts = {}

    def check(name, keys, rows):
        filename = name + ".csv"
        counts[filename] = _compare(out, filename, keys.split(), rows)

    def fit(ids, k, y, s="sichuan5", spec=""):
        x, z = v[s][ids-k], v[y][ids]
        if spec in ("year", "season"):
            group = (DATES.year if spec == "year" else DATES.month)[ids]
            pair = pd.DataFrame({"x": x, "z": z})
            x, z = (pair - pair.groupby(group).transform("mean")).to_numpy().T
        if spec == "partial_spot":
            x, z = _partial(x, z, v["spot"][ids-k])
        return dict(lag=k, outcome=y, signal=s, **_stats(x, z))

    windows = []
    for k, y in product(LAGS, OUT):
        for window, mask in (("common", nested[3]), ("through", nested[k]), ("available", exact[k])):
            windows.append(dict(window=window, **fit(np.flatnonzero(mask), k, y)))
    check("windows", "window lag outcome signal", windows)

    groups = dict(base=main, same_report=main[~switch.to_numpy()[main]],
                  omit_202310=main[labels[main] != "2023-10"], year=main, season=main,
                  partial_spot=main, jul_sep=main[DATES.month[main].isin([7, 8, 9])])
    for year in np.unique(DATES.year[main]):
        keep = DATES.year[main] == year
        groups[f"only_{year}"], groups[f"exclude_{year}"] = main[keep], main[~keep]
    for j, run in enumerate(np.split(main, np.flatnonzero(np.diff(main) != 1)+1), 1):
        groups[f"omit_run_{j}"] = np.setdiff1d(main, run)
    contrasts = []
    for spec, ids in groups.items():
        signals = ("sichuan5", "spread", "delta_price")
        if spec == "base":
            signals = (*BILLS, "sichuan4", "ore", "other", "spot", "spread")
        elif spec == "partial_spot":
            signals = ("sichuan5",)
        for s, y, k in product(signals, ROUTES if spec == "base" else OUT, LAGS):
            contrasts.append(dict(spec=spec, **fit(ids, k, y, s, spec)))
    for h in (1, 2):
        valid = d.sichuan5.shift(-h).rolling(4+h).count().eq(4+h)
        for k, y in product(range(-h, 4), OUT):
            contrasts.append(dict(spec=f"placebo_{h}", **fit(main[valid.to_numpy()[main]], k, y)))
    check("contrasts", "spec lag outcome signal", contrasts)

    # Removing source level m invalidates response dates m through m+4 for all four lags,
    # but only m through m+2 for a single t-1 spread change.
    deletions = []
    for family, width in (("outcome", 1), ("source", 5)):
        for m in np.unique(main[:, None] - np.arange(width)):
            ids = main[(main < m) | (main >= m+width)]
            for s, y, k in product(("sichuan5", "spread"), OUT, LAGS):
                deletions.append(dict(family=family, removed=labels[m], excluded=len(main)-len(ids),
                                      **fit(ids, k, y, s)))
    check("deletions", "family removed lag outcome signal", deletions)

    events = []
    for m in [None, *np.unique(main[:, None] - np.arange(3))]:
        ids = main if m is None else main[(main < m) | (main > m+2)]
        for y in OUT:
            z = v[y][ids]
            metrics = _stats(v["spread"][ids-1], z)
            metrics.pop("zero")
            events.append(dict(outcome=y, removed="none" if m is None else labels[m],
                               dropped="|".join(labels[np.setdiff1d(main, ids)]) or np.nan,
                               up=sum(_sign(z) > 0), spot_same=sum(_sign(v["delta_price"][ids-1])*_sign(z) > 0),
                               partial_cost=_r(*_partial(v["sichuan5"][ids-1], z, v["spot"][ids-1])), **metrics))
    check("source_event", "outcome removed", events)

    # A printed one-point move leaves the two half-point intervals touching.
    du = a.sc_pct.diff()
    bound = gap.abs().where(gap.mul(du, axis=0) < 0, 0.).where(du.abs() >= 1)
    opposite = bound.gt(0).all(axis=1)
    static = bound.assign(month=labels, common=nested[3], selected_switch=switch, util_change_pp=du,
                          all_bills_opposite=opposite, least_bound=bound.min(axis=1).where(opposite))
    check("static_check", "month", static.loc[exact[0]])
    alternatives = []
    for bill, y in product(BILLS, (*OUT, "per_day", "tonnes")):
        stat = _stats(gap[bill].to_numpy()[main-1], v[y][main])
        alternatives.append(dict(bill=bill, outcome=y, **{k: stat[k] for k in ("same", "r", "rho")}))
    check("spread_sensitivity", "bill outcome", alternatives)

    benchmarks = []
    for name, mask in (("common", nested[3]), ("through_1", nested[1]), ("available_1", exact[1])):
        ids = np.flatnonzero(mask)
        g, p, c, o, b = (v[k][ids-1] for k in ("spread", "delta_price", "delta_bill", "delta_ore", "delta_other"))
        for y in (*ROUTES, "relative_total", "relative_others"):
            z = v[y][ids]
            sg, sp, sz = _sign(g), _sign(p), _sign(z)
            cov = np.cov([z, g, p, -o, -b], ddof=1)[0, 1:]
            benchmarks.append(dict(group=name, n=len(z), outcome=y, spread_r=_r(g,z), spot_r=_r(p,z),
                                   spread_vs_price=_r(g,p), bill_vs_ore=_r(c,o), spread_hits=sum(sg*sz > 0),
                                   price_hits=sum(sp*sz > 0), up=sum(sz > 0), down=sum(sz < 0), flat=sum(sz == 0),
                                   price_spread_disagree=sum(sg != sp), cov_spread=cov[0], cov_price=cov[1],
                                   cov_neg_ore=cov[2], cov_neg_other=cov[3]))
    check("benchmarks", "group outcome", benchmarks)
    _diagnostics(check, v, a, main, contrasts, deletions)
    _expansion(check, out, a, d, main)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    counts = verify(args.home, args.out)
    print(json.dumps(dict(tables=len(counts), rows=sum(counts.values()), by_table=counts)))


if __name__ == "__main__":
    main()
