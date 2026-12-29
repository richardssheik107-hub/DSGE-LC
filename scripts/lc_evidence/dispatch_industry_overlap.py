"""#836 align signed Tonghui proxy levels with two direct capacity layers."""
from pathlib import Path

import numpy as np

from . import dispatch_industry_direct as direct, dispatch_industry_routes as routes
from .record import fingerprints, mapped, months, require, rows


FILES = list(dict.fromkeys([*routes.FILES, *direct.FILES, Path(__file__).resolve()]))
MATCHES = {
    "single16": ("single29", "full25", "2024-03", "2025-06", 16),
    "cross21": ("later34", "main21", "2023-10", "2025-06", 21),
}
NORMALS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1))


def geometry(r, axis_max=direct.old.AXIS_MAX):
    """Geometry of two adjacent layers, in the original calibrated tonnes.

    Let M be the printed axis maximum, H its measured height in points,
    and r=M/H. Allow each tick or layer endpoint an error of half a point.
    The scale correction g=H/(H+delta_H) is common across the entire chart,
    with delta_H in [-1,1]. For true capacities C and printed centres c,
    put d=C/g-c. With bottom, joint and top endpoint errors e0,e1,e2,
    d=r*(e1-e0,e2-e1). The three pairwise endpoint error differences are
    thus bounded by one point: |d_sc|, |d_mica| and |d_sc+d_mica| <= r.
    Conversely these inequalities allow a common translation of the three
    endpoint errors into [-.5,.5], so this is the exact shared-boundary set.

    For an overlap feasibility problem, set alpha=1/g and x=alpha*C.
    A proxy band [lo,hi] becomes alpha*lo <= x <= alpha*hi, and each
    shared-boundary constraint has the linear form N@(x-c) <= r.
    """
    r, axis_max = float(r), float(axis_max)
    require(np.isfinite([r, axis_max]).all() and 0 < r < axis_max, "#836 positive chart geometry")
    inverse = (1 - r / axis_max, 1 + r / axis_max)
    return dict(r=r, axis_max=axis_max, g_bounds=(1 / inverse[1], 1 / inverse[0]),
                inverse_g_bounds=inverse, normals=NORMALS)


def _indices(panel, dates):
    lookup = {day: i for i, day in enumerate(panel["month"])}
    require(len(lookup) == len(panel["month"]) and set(dates) <= set(lookup),
            "#836 missing or duplicate matched month")
    return np.asarray([lookup[day] for day in dates], dtype=int)


def _align(proxy, chart, bars, calibration, matches):
    result = {}
    for label, (source, chart_source, first, last, count) in matches.items():
        q_panel, c_panel = proxy[source], chart[chart_source]
        date_set = set(q_panel["month"]) & set(c_panel["month"])
        dates = tuple(months(first, last))
        require(tuple(sorted(date_set)) == dates and len(dates) == count, "#836 fixed calendar join")
        qi, ci = _indices(q_panel, dates), _indices(c_panel, dates)
        days = q_panel["days"][qi]
        require(np.array_equal(days, c_panel["days"][ci]), "#836 natural days must agree")
        selected = {key: q_panel[key][qi] for key in ("q", "rate", "days")}
        qu = {}
        for key, half in (("half", .5), ("wide", 5)):
            lo, hi = routes.limits(selected, "month", half)
            qu[key] = dict(lo=lo[:, :2], hi=hi[:, :2])
        chart_lo, chart_hi = c_panel["lo"][ci], c_panel["hi"][ci]
        center = np.asarray([[bars[month][route] for route in direct.ROUTES] for month in dates],
                            dtype=float)
        require(center.shape == chart_lo.shape == chart_hi.shape == (count, 2)
                and np.all((0 < chart_lo) & (chart_lo <= center) & (center <= chart_hi)),
                "#836 direct centres must be inside the signed rectangles")
        across = source == "later34"
        result[label] = dict(
            month=dates, days=days, q=selected["q"][:, :2], rate=selected["rate"][:, :2],
            quo=qu, chart=dict(center=center, lo=chart_lo, hi=chart_hi, **calibration),
            edition_break=np.asarray([across and month in routes.BREAKS for month in dates]),
            unsupported_edge=np.asarray([across and month == "2023-10" for month in dates]),
        )
    return result


def load(study, lab, edition):
    """Return fixed matched input panels and aggregate-only source provenance."""
    proxy, route_receipt = routes.load(lab)
    chart, chart_receipt = direct.load(study, edition)
    archive = Path(study) / "供给扩张_20261225/同源口径A"
    bars = mapped(rows(archive / direct.EDITIONS[edition] / "stack.csv",
                       chart_receipt["stack_sha256"]), "month")
    require(tuple(bars) == chart["full25"]["month"], "#836 exact signed stacked calendar")
    result = _align(proxy, chart, bars, geometry(direct.old.axis_error(bars)), MATCHES)
    summary = {
        "sha256_lf": fingerprints(FILES),
        "routes_sha256": route_receipt["registered_sha256"],
        "chart_sha256": chart_receipt["stack_sha256"],
        "source_sha256": chart_receipt["source_sha256"],
        "panels": {
            key: dict(levels=len(p["month"]), edition_breaks=int(p["edition_break"].sum()),
                      unsupported_edges=int(p["unsupported_edge"].sum()))
            for key, p in result.items()
        },
    }
    return result, summary
