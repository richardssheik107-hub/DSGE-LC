"""Paired-grade diagnostic on the 216 price archive. No fitting of model parameters."""

import argparse
from pathlib import Path

from . import emp216_grade_analysis as an, emp216_grade_panel as panel, emp216_grade_switch as switch
from . import emp216_grade_load as load
from .record import ROOT, VERIFY, digest, finish, fingerprints, private_directory, read, require

ADD = ROOT / "references/lc_evidence_emp216_grade_axes_20261225.json"
FILES = [*panel.FILES, ADD, Path(an.__file__), *switch.FILES, *load.FILES, Path(__file__)]
OUT = VERIFY / panel.DESIGN.name
METHODS = ["no_total", "geom", "count", "ratio_of_means", "close_spread", "real_gap", "level"]
PRIMARY = {"grade": ["atk_BI"], "matched": ["atk_BI", "wind_HB"],
           "wind": ["wind_HB"], "hydro": ["wind_HB"], "balance": ["wind_HB"]}
VARIANTS = {
    "grade": [("atk_BI", "grade_axis"), ("atk_BI", "hydroxide_axis"),
              ("atk_BI_smm", "main"), ("smm_BI_atk", "main"), ("smm_BI", "main")],
    "matched": [(k, "main") for k in ("smm_BI", "smm_HB", "atk_HB", "atk_BI_smm", "smm_BI_atk",
                                      "wind_HB_atk", "atk_HB_wind", "wind_HB_smm", "smm_HB_wind")]
               + [("atk_BI", k) for k in ("grade_axis", "hydroxide_axis")],
    "wind": [(k, "main") for k in ("dw_BI", "dw_HB", "wind_HB_dw", "dw_HB_wind")],
}


def cases():
    for period, pairs in PRIMARY.items():
        for outcome in an.OUTCOMES[period]:
            for pair in pairs:
                yield True, period, pair, outcome, "main"
                if outcome in an.EXPONENTS:
                    for method in METHODS:
                        yield False, period, pair, outcome, method
                    if period in ("matched", "wind"):
                        yield False, period, pair, outcome, "mines"
                    if period in ("wind", "grade", "matched"):
                        yield False, period, pair, outcome, "tail"
            if outcome in an.EXPONENTS:
                for pair, method in VARIANTS.get(period, []):
                    yield False, period, pair, outcome, method


def scores(p, q):
    main, omit, checks = [], [], []
    for primary, period, pair, outcome, method in cases():
        for lag in ([1] if method == "tail" else panel.PLAN["clocks"]):
            rec = an.aligned(p, q, period, pair, outcome, lag, method)
            key = dict(period=period, pair=pair, outcome=outcome, method=method, lag=lag)
            row = {**key, **an.basic(rec["a"])}
            if method in ("real_gap", "level", "grade_axis", "hydroxide_axis"):
                row["spread_variation"] = None
            if primary:
                extra, details = an.drops(rec, key)
                main.append({**row, **extra, **an.bounds(rec), **an.split(rec, period)})
                omit.extend(details)
            else:
                checks.append(row)
    return main, omit, checks


def brief(row, fields=None):
    return {k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()
            if (fields is None or k in fields) and v is not None}


def run(root, archives, out):
    out = private_directory(out)
    require(digest(panel.DESIGN, True) == read(ADD)["main_design"], "Plan changed")
    require(digest(ADD, True) == read(switch.DESIGN)["axes_lf"], "Axes changed")
    require(digest(switch.DESIGN, True) == read(load.DESIGN)["switch_lf"], "Checks changed")
    p, q = panel.assemble(root, archives)
    main, omit, checks = scores(p, q)
    more, trace = switch.sensitivity(root, p, q)
    rates, frame = load.allocation(root, q, trace)
    census = []
    for code in [*panel.PRODUCTS, *panel.MATCH]:
        for a, b in (("2020-01", "2025-09"), ("2025-10", "2026-06")):
            r = [x for (k, t), x in p.items() if k == code and a <= t <= b]
            census.append(dict(pair=code, start=a, end=b, days=sum(x["n"] for x in r),
                               active=sum(x["n"] > 0 for x in r), minimum=min(x["n"] for x in r),
                               at_least_five=sum(x["n"] >= 5 for x in r),
                               at_least_ten=sum(x["n"] >= 10 for x in r),
                               disjoint=sum(x["disjoint"] or 0 for x in r)))
    keep = ("period", "pair", "outcome", "lag", "method", "n", "partial", "extra_r2")
    result = dict(sha256_lf=fingerprints(FILES), coverage=census, **more, **rates,
                  n=dict(prices=len(p), production=len(q), main=len(main), omit=len(omit), checks=len(checks),
                         extra=len(trace), load=len(frame)),
                  main=[brief(r) for r in main if r["outcome"] in an.EXPONENTS],
                  comparison=[brief(r, keep) for r in checks if r["lag"] == 1],
                  auxiliary=[brief(r, keep) for r in main if r["outcome"] not in an.EXPONENTS
                             and r["lag"] in (0, 1)])
    return finish(out, result, {"prices.csv": p.values(), "production.csv": q.values(),
                                "main.csv": main, "changes.csv": checks, "delete_dates.csv": omit,
                                "product_checks.csv": trace, "load.csv": frame})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "archives", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(run(args.root, args.archives, args.out)["n"])
