"""Exploratory LC receipt and calendar-spread identities, on fixed dated cohorts only."""
import numpy as np

from .record import close, require

GROUP = ["reference", "further_crosses", "both_cross", "after_cutoff"]


def center(x):
    return x-np.mean(x)


def norm(x, y):
    return float(np.linalg.norm(center(x))*np.linalg.norm(center(y)))


def corr(x, y):
    require(len(x) == len(y) and np.isfinite(x+y).all(), "Paired support only")
    den = norm(x, y)
    if den == 0.:
        return None
    return float(center(x)@center(y)/den)


def tied(x):
    """Rank from zero with equal weights for ties."""
    return np.array([np.count_nonzero(x < a)+.5*(np.count_nonzero(x == a)-1) for a in x])


def residual(x, labels):
    y = np.empty(len(x))
    for k in np.unique(labels):
        y[labels == k] = center(x[labels == k])
    return y


def partial(x, y, z):
    """Condition linearly on the prior quote (or prior reported level)."""
    z = center(z)
    if z@z == 0:
        return None
    return corr(center(x)-z*((center(x)@z)/(z@z)), center(y)-z*((center(y)@z)/(z@z)))


def bounds(values):
    finite = [v for v in values if v is not None]
    return dict(cases=len(values), available=len(finite), span=[min(finite), max(finite)] if finite else None)


def deletions(ix, width):
    """Remove consecutive origin months. Never recalculate a price change through a removed month."""
    require(len(ix) > width+2 and np.all(np.diff(ix) == 1), "Consecutive quote months")
    return [(ix < t) | (ix >= t+width) for t in range(ix[0], ix[-1]-width+2)]


def stats(x, y, ix):
    value = corr(x, y)
    require(value is not None, "Degenerate series")
    groups = ix % 4
    u, v = residual(x, groups), residual(y, groups)
    within = float(u@v/norm(x, y))
    between = float(center(x-u)@center(y-v)/norm(x, y))
    close(within+between, value, 1.e-11)
    year = ix//12
    z = groups+4*year
    return dict(raw=value, spearman=corr(tied(x), tied(y)), within=within, between=between,
                by_cycle=corr(u, v), by_year=corr(residual(x, year), residual(y, year)),
                by_both=corr(residual(x, z), residual(y, z)),
                per_group={k: corr(x[groups == i], y[groups == i]) for i, k in enumerate(GROUP)},
                remove={str(w): bounds([corr(x[m], y[m]) for m in deletions(ix, w)]) for w in (1, 3)})


def projection(g, w, b, h, denom):
    """Centered one-variable projection onto an earlier stock. Never a structural attribution."""
    q = center(w)
    require(denom > 0. and q@q > 0., "Projection scale")
    def split(y):
        y = center(y)
        predicted = q*((q@y)/(q@q))
        close(float(q@(y-predicted))/norm(q, y), 0., 1.e-11)
        s = [float(center(g)@v/denom) for v in (y, predicted, y-predicted)]
        close(s[0], s[1]+s[2], 1.e-11)
        return s
    values = dict(basis=split(b), curve=split(h), far=split(b-h))
    for a, x, y in zip(*values.values(), strict=True):
        close(a, x+y, 1.e-11)
    return values


def compare(w, b, h, growth, end_scale, ix, full):
    """b and h can be levels or dated changes. Both term spreads have the near-minus-far sign."""
    den = norm(w, b)
    q = projection(growth, w, b, h, end_scale)
    def association(y):
        return stats(w, y, ix) if full else corr(w, y)

    part = [float(center(w)@center(v)/den) for v in (b, b-h, h)]
    close(part[1]+part[2], part[0], 1.e-11)
    return dict(basis=association(b), curve=association(h), association_split=part, projected=q,
                growth_stock=corr(growth, w), relative_scale=norm(growth, b)/end_scale)


def flow(price, stock, reg, logout, ix, full):
    """Price at i vs newly recorded changes from i+1 through j-1 only."""
    inc = corr(price, stock)
    out = dict(net=stats(price, stock, ix) if full else inc)
    if reg is not None:
        require(np.array_equal(reg-logout, stock), "Gross counts do not reconcile")
        den = norm(price, stock)
        a, b = [float(center(price)@center(v)/den) for v in (reg, -logout)]
        close(a+b, inc, 1.e-11)
        out.update(reg=a, minus_cancel=b, rolling_in=corr(price, reg), rolling_out=corr(price, logout))
    return out


def span_name(i, j):
    return f"{i+1}-{j+1}"


def panel(z, ix, sessions, spans, stock="w", lag=1, field="f", full=False):
    require(np.all(np.diff(ix) == 1), "Ordered origins")
    basis = (z[field+"1"]-z["p"])[ix]
    curve = (z[field+"1"]-z[field+"2"])[ix]
    w = z[stock+str(lag)][ix]
    g = z["g"][ix]
    gap = z["gap"][ix, 0]
    require(np.all(gap[:, None] == z["gap"][ix]) and np.isfinite(basis+curve+w).all(), "Fixed sample")
    results, movements = {}, {}
    for i in sessions:
        b, h = basis[:, i], curve[:, i]
        result = compare(w[:, i], b, h, g[:, i], norm(g[:, i], b), ix, full)
        result["curve30"] = corr(w[:, i], h*30/gap)
        result["am_spot"] = corr(w[:, i], (z["am"]-z["p"])[ix, i])
        results[str(i+1)] = result

    for i, j in spans:
        db, dh = [q[:, j]-q[:, i] for q in (basis, curve)]
        end_scale = norm(g[:, j], basis[:, j])
        a = compare(w[:, i], db, dh, g[:, i], end_scale, ix, full)
        a.update(given_basis=partial(w[:, i], db, basis[:, i]),
                 given_curve=partial(w[:, i], dh, curve[:, i]),
                 curve30=corr(w[:, i], dh*30/gap))
        early = (z["am"]-z["p"])[ix]
        a["am_spot"] = corr(w[:, i], early[:, j]-early[:, i])
        # w[:,j] uses the stock recorded on session j-lag. The initial baseline here is session i.
        # The span boundaries never include a gross change dated on session i or j.
        require(j-lag > i, "Need intervening sessions")
        initial = w[:, i+lag]
        change = w[:, j]-initial
        reg = logout = None
        if stock in ("w", "fixed") and ix[0] >= 8:
            reg, logout = [z[stock+"_"+name][ix, i+1:j-lag+1].sum(1) for name in ("reg", "logout")]
        a["following"] = {k: flow(x, change, reg, logout, ix, full)
                          for k, x in (("basis", basis[:, i]), ("curve", curve[:, i]))}
        movements[span_name(i, j)] = a

    return dict(n=len(ix), n_by_cycle=np.bincount(ix % 4, minlength=4).tolist(),
                levels=results, movements=movements)
