"""Conditional timing experiment with monthly moving-average issue costs.

The incoming price is a scenario. Holding it constant within a month makes the
stock unit cost move monotonically towards it. No volume, utilization or turnover
is inferred from the choice of average. The LP deliberately relaxes stock flows.
"""
import numpy as np
from scipy.optimize import linprog

from .record import close, require


def branches(z, low, high):
    """All directions compatible with at least one state trajectory.

    Continuing from [l,h], a rising step to an incoming price p can give
    any point in [l,p], a falling step any point in [p,h]. A zero-length
    direction at an endpoint is also covered by the other branch.
    """
    if not len(z):
        yield ()
        return
    if low < z[0] or low == high == z[0]:
        for tail in branches(z[1:], low, z[0]):
            yield (1, *tail)
    if high > z[0]:
        for tail in branches(z[1:], z[0], high):
            yield (-1, *tail)


def pair_minimum(incoming, opening, cpi, net, split):
    """Independent endpoint certificate for the last two strictly ordered months."""
    za, zb = incoming[-2:]
    low, high = min(*opening, *incoming[:-2]), max(*opening, *incoming[:-2])
    points = [low, high] + ([za] if low < za < high else [])
    # At a given August opening x, the August issue should be as expensive
    # and the September issue as cheap as possible. By pieces this is a
    # concave minimization in the August closing basis y between x and za.
    differences = [net[-2]-net[-1]-(max(x, y) if split else y)/cpi[-2]+min(y, zb)/cpi[-1]
                   for x in points for y in (x, za)]
    return max(0., min(differences))


def minimum(incoming, opening, cpi, net, load, split, last_pair):
    """Enumerate price-order branches and certify each LP by its dual.

    net is spot less four non-ore items in real yuan. Incoming and opening
    are nominal ore expense per tonne of output at fixed design units.
    A missing net value never removes a month from the stock recursion.
    """
    z, pi, b = (np.asarray(x, dtype=float) for x in (incoming, cpi, net))
    n = len(z)
    require(len(pi) == len(b) == len(load) == n >= 2 and min(z) > 0 and min(pi) > 0
            and 0 < opening[0] <= opening[1], "Inventory inputs")
    ok = np.isfinite(b) & np.isfinite(np.asarray(load, dtype=float))
    require(ok[-2:].all() and load[-2] < load[-1], "Ordered last pair")
    if last_pair:
        ok[:-2] = False
    ii, jj = np.where(np.less.outer(load, load) & np.logical_and.outer(ok, ok))
    # Columns are opening and n closings, n issues, then the lower bound R.
    units = np.eye(2*n+2)
    prev, end, issue = units[:n], units[1:n+1], units[n+1:-1]
    gaps = issue[jj]/pi[jj, None] - issue[ii]/pi[ii, None] - units[-1]
    eq = None if split else end-issue
    rhs = None if split else np.zeros(n)
    best = None
    cases = 0
    for seq in branches(z, *opening):
        s = np.asarray(seq)[:, None]
        A = np.vstack([gaps, (prev-issue)*s, (issue-end)*s, end*s])
        d = np.r_[b[jj]-b[ii], np.zeros(2*n), z*s[:, 0]]
        result = linprog(units[-1], A_ub=A, b_ub=d, A_eq=eq, b_eq=rhs,
                         bounds=[opening]+[(0., None)]*(2*n+1), method="highs")
        require(result.success, "Inventory LP")
        x = result.x
        require(max(A@x-d) < 1e-6 and min(x) >= -1e-6
                and opening[0]-1e-6 <= x[0] <= opening[1]+1e-6, "Stock path")
        if not split:
            require(np.max(np.abs(eq@x)) < 1e-6, "Receipt timing")
        lower, upper = result.lower.marginals, result.upper.marginals
        y = result.ineqlin.marginals
        dual = A.T@y + lower + upper
        if not split:
            dual += eq.T@result.eqlin.marginals
        require(min(lower) >= -1e-8 and max(upper) <= 1e-8 and max(y) <= 1e-8
                and max(abs(dual-units[-1])) < 1e-8, "Stock dual")
        close(d@y+lower[0]*opening[0]+upper[0]*opening[1], result.fun, 1e-5)
        issue_cost = x[n+1:-1]
        g = b - issue_cost/pi
        close(max(0., max(g[ii]-g[jj])), result.fun, 1e-5)
        if best is None or result.fun < best["minimum"]:
            best = dict(minimum=float(result.fun),
                        end_values="|".join(f"{a:.12g}" for a in x[:n+1]),
                        issue_values="|".join(f"{a:.12g}" for a in issue_cost))
        cases += 1
    if last_pair:
        close(best["minimum"], pair_minimum(z, opening, pi, b, split), 1e-5)
    return dict(branches=cases, **best)


def carry(incoming, opening, cpi, net, output):
    """Sharp end-May stock requirement for removing the August–September reversal.

    Output units are tonnes of LC equivalent use of ore at a fixed recipe.
    This is not an LC stock, ore purchases or a national accounting identity.
    There is no loss, throughput ceiling, lead time, financing limit or cap on
    receipts. A constructive path attains equality in this simplified ledger.
    """
    z = np.asarray(incoming, dtype=float)
    use = np.asarray(output, dtype=float)
    require(len(z) == len(use) == len(cpi) == len(net) == 9 and min(use) > 0,
            "Jan to Sep usage needed")
    high = max(opening[1], max(z[:5]))
    floor = max(z[5:8])
    a, b = z[-2:]
    delta = net[-2]-net[-1]
    threshold = cpi[-2]*(delta+a/cpi[-1])
    # If the July closing cost is at or below a, the August issue does not
    # exceed the August close or the September issue. The CPI difference alone
    # cannot close this gap. Otherwise the September issue is at least a.
    require(b >= a and delta > max(0., a*(1/cpi[-2]-1/cpi[-1]))
            and z[5] == floor < threshold < high, "Check price-order assumptions")
    # June and July receipts are below the required closing cost for July.
    # All three issue averages must be at least threshold. Only May carry
    # can supply a premium above floor, and its unit premium is at most high-floor.
    needed = use[5:8].sum()*(threshold-floor)/(high-floor)
    # Start with sufficient high-cost inventory or buy it in the peak month.
    # June's cheap receipts mix down to threshold. Buy September ore after
    # all August issues. Book all receipts and issues, including dates with no gap.
    start = int(np.argmax(z[:5])) if high > opening[1] else -1
    begin = 0. if start >= 0 else float(use[:5].sum()+needed)
    pre, post = np.zeros(9), np.zeros(9)
    if start >= 0:
        pre[:start] = use[:start]
        pre[start] = use[start:5].sum()+needed
    pre[5] = use[5:8].sum()-needed
    post[7] = use[8]
    basis = high if start == -1 else opening[0]
    qty, value = begin, begin*basis
    closes, issues = [], []
    for j, price in enumerate(z):
        value += pre[j]*price
        qty += pre[j]
        require(qty+1e-7 >= use[j], "Short of ore")
        issue = value/qty
        value += post[j]*price-use[j]*issue
        qty += post[j]-use[j]
        issues.append(issue)
        closes.append(qty)
    close(closes[4], needed, 1e-6)
    close(qty, 0., 1e-6)
    close(value, 0., 1e-4)
    close(issues[-1], a, 1e-5)
    for x in issues[5:8]:
        close(x, threshold, 1e-5)
    close(delta, issues[7]/cpi[7]-issues[8]/cpi[8], 1e-5)
    fmt = lambda row: "|".join(f"{a:.12g}" for a in row)
    return dict(min_share_3m=float(needed/use[5:8].sum()), min_vs_aug=float(needed/use[7]),
                min_vs_may=float(needed/use[4]), min_ore_lc_equiv=float(needed),
                witness_opening_qty=begin, witness_opening_basis=basis,
                receipts_before=fmt(pre), usage=fmt(use), receipts_after=fmt(post),
                ending_quantities=fmt(closes), incoming=fmt(z), issued_basis=fmt(issues))
