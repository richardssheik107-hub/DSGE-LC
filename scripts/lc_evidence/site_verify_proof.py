"""Exact arithmetic for short-lag E07 and for two-line construction progress."""

from fractions import Fraction as F
from itertools import product
from math import ceil, comb, floor

from model.dsge.parameters import Parameters

from . import project_case
from .record import audit, months, require, read
from .site_verify_producer import PLAN, RULES


def _symbol(lag, beta, chi, omega):
    """Power coefficients for x=sqrt(beta) cos(v), including beta weights."""
    out = [chi] + [F(0)] * (lag-1)
    prior, current = [F(1)], [F(0), F(1)]
    for _ in range(1, lag):
        for j, v in enumerate(current):
            out[j] += 2*omega*v
        following = [F(0)] + [2*v for v in current]
        for j, v in enumerate(prior):
            following[j] -= beta*v
        prior, current = current, following
    return out


def bernstein(power, left, width):
    """Exact coefficients after restricting to a subinterval and rescaling."""
    n = len(power)-1
    shifted = [sum(power[j]*comb(j, k)*left**(j-k) for j in range(k, n+1))*width**k
               for k in range(n+1)]
    return [sum(shifted[k]*F(comb(i, k), comb(n, k)) for k in range(i+1)) for i in range(n+1)]


def original_bounds():
    p = Parameters()
    b, chi, omega = [F(str(x)) for x in (p.beta, p.chi_j, p.congestion)]
    n = PLAN["subdivisions"]
    width = F(2, n)
    results = []
    for lag in range(1, 8):
        f = _symbol(lag, b, chi, omega)
        low = min(min(bernstein(f, -1+i*width, width)) for i in range(n))
        require(low > 0, "Short-lag lower bound failed")
        results.append(dict(lag=lag, lower=float(low), exact=str(low)))
    x = F(41, 50)
    v = sum(a*x**i for i, a in enumerate(_symbol(8, b, chi, omega)))
    require(x*x <= b and v < 0, "No negative symbol at this point")
    return dict(bounds=results, lag8_x=str(x), lag8_symbol=str(v), lag8_value=float(v))


def profile(start, commissioned, rule, dates):
    """Percent of service completed by the end of each observation month."""
    duration = commissioned-start
    require(duration > 0 and rule in RULES, "Line dates")
    output = []
    for t in dates:
        if t <= start:
            output.append(F(0))
        elif t >= commissioned:
            output.append(F(100))
        elif rule == "even_work":
            output.append(F(100*(t-start), duration))
        else:
            output.append(F(50)+F(50*(t-start-1), duration-1))
    return output


def minimax(first, second, observed):
    """Intersect the upper and lower constraints for a common first-line weight.

    For each signed residual a+b*w, feasibility at error d requires
    a+b*w <= d. Positive slopes cap w, negative slopes bound it below.
    All pairwise intersections and the two endpoint bounds are sharp.
    """
    require(len(first) == len(second) == len(observed) > 0, "Observation dates")
    lines = [(sgn*(v-y), sgn*(u-v)) for u, v, y in zip(first, second, observed)
             for sgn in (1, -1)]
    increasing = [(a, b) for a, b in lines if b > 0]
    decreasing = [(a, b) for a, b in lines if b < 0]
    error = max(F(0), *(min(a, a+b) for a, b in lines))
    for (a, b), (c, d) in product(increasing, decreasing):
        error = max(error, (b*c-d*a)/(b-d))
    low = max([F(0)] + [(error-a)/b for a, b in decreasing])
    high = min([F(1)] + [(error-a)/b for a, b in increasing])
    require(low <= high, "No witness at the minimax bound")
    weight = (low+high)/2
    require(max(a+b*weight for a, b in lines) == error, "Exact minimax check")
    return error, weight


def no_integer_match(dates, support, observed):
    """Even if starts are arbitrarily early, reported precision precludes a match."""
    require(dates == [4, 10, 16, 22] and len(support) == 15 and
            {x for _, x, _ in support} == {10, 11, 12}
            and {x for _, _, x in support} == {13, 14, 15, 16, 17}
            and observed == [20, 41, 85, 100], "Calendar scope")
    band = F(str(PLAN["rounding_pp"][0]))
    p1, p2, p3 = observed[:3]
    tail = 100-p3-band
    # If both lines are commissioned by date 16, progress must be 100.
    # Otherwise the second commissioning date is 17 and its remaining
    # service at date 16 is 1/k of its total for a positive integer k.
    # For both rules k >= the number of construction months.
    max_l2 = floor(100/tail)
    require(p3+band < 100 and 17-max_l2 >= dates[1], "Late line may have started earlier")
    implied = []
    for end in (10, 11, 12):
        # Only line 1 has contributed at both early dates. Extrapolate its
        # between-date linear increments to completion to bound its weight.
        scale = F(end-dates[1], dates[1]-dates[0])
        w_low = p2-band + scale*(p2-p1-2*band)
        w_high = p2+band + scale*(p2-p1+2*band)
        a = (100-w_high)/(100-p3+band)
        b = (100-w_low)/(100-p3-band)
        require(3 < a <= b < 4, "Possible integer terminal share")
        implied.append(dict(first=end, k_min=float(a), k_max=float(b)))
    # If L2 >= 10 and the first line is already complete, how many full
    # service months must still be left in the second line at date 16?
    # With h < L2 service periods left, missing project progress is at most
    # 100*w2*h/k. An unstarted line has h >= L2 and also meets these bounds.
    needed = {}
    for name, weight in (("all", F(1)), ("half", F(1, 2))):
        needed[name] = {rule: ceil(tail*k/(100*weight))
                        for rule, k in [("even_work", 10), ("equal_margin", 18)]}
        require(max(needed[name].values()) <= 10, "Unstarted line")
    return dict(late_line_max_lag=max_l2, implied_denominator=implied,
                remaining_months_needed_if_L2_at_least_ten=needed)


def project():
    facts = read(audit("project_case"))["cip"]
    require([(r["source"], r["page"]) for r in facts] == list(project_case.CIP_PAGES.items()),
            "Evidence page mismatch")
    observed = [F(str(r["engineering_progress_pct"])) for r in facts]
    dates = [len(months("2021-03", end)) for end in PLAN["events"]]
    support = sorted({(r["second_convention"], r["L1"], r["L2"]) for r in project_case.timings()})
    proof = no_integer_match(dates, support, observed)
    rows = []
    # Enumeration is a descriptive sensitivity. The preceding proof
    # does not impose the earliest month used in this finite search.
    for rule in RULES:
        for convention, a, b in support:
            first = {v: profile(v, a, rule, dates) for v in range(-3, a)}
            second = {v: profile(v, b, rule, dates) for v in range(-3, b)}
            for i, j in product(first, second):
                left, right = first[i], second[j]
                error, weight = minimax(left, right, observed)
                fit = [v+(u-v)*weight for u, v in zip(left, right)]
                rows.append(dict(rule=rule, convention=convention, use1=a, use2=b,
                                 start1=i, start2=j, lag1=a-i, lag2=b-j, weight1=float(weight),
                                 error_pp=float(error), exact_error=str(error), exact_weight=str(weight),
                                 equal_weight_error_pp=float(max(abs((u+v)/2-y)
                                                                   for u, v, y in zip(left, right, observed))),
                                 **{key: float(x) for key, x in zip(PLAN["events"], fit)}))

    def included(row, kind):
        x, y = row["start1"], row["start2"]
        if kind == "ceremony":
            return x == y == 0
        if kind == "delayed_long":
            return min(x, y) >= 0 and min(row["lag1"], row["lag2"]) >= 10
        if kind == "delayed_any":
            return min(x, y) >= 0
        require(kind == "dec2020_any", "Unknown calendar")
        return True

    groups = []
    names = sorted({r[0] for r in support})
    for rule, convention, kind in product(RULES, names, PLAN["start_windows"]):
        part = [r for r in rows if r["rule"] == rule and r["convention"] == convention
                and included(r, kind)]
        best = min(part, key=lambda v: F(v["exact_error"]))
        counts = [sum(F(v["exact_error"]) <= F(str(t)) for v in part)
                  for t in PLAN["rounding_pp"]]
        require(counts[0] == 0, "Finite and unbounded start checks disagree")
        groups.append(dict(rule=rule, convention=convention, window=kind, cases=len(part),
                           compatible=counts, best=best,
                           equal_weight_min_pp=min(r["equal_weight_error_pp"] for r in part)))
    return dict(proof=proof, unique_line_calendars=len(rows), checks=groups), rows
