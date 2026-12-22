"""Repricing and rolling-spot covariance identities on fixed paired months."""
import numpy as np

from .record import close, require

SPANS = [(0, 9), (0, 2), (2, 5), (5, 9), (0, 4), (4, 9)]
STEPS = [(i, i+1) for i in range(9)]
MAIN = ["1-10", "3-6"]
TERMS = ["reprice", "window", "interaction", "rescale"]
VALUES = ["initial", *TERMS, "ending"]


def title(i, j):
    return str(i+1)+"-"+str(j+1)


def center(x):
    return x-x.mean()


def norm(x, y):
    den = np.linalg.norm(center(x))*np.linalg.norm(center(y))
    require(np.isfinite(den) and den > 0., "Undefined scale")
    return den


def coefficient(x, y):
    return float(center(x)@center(y)/norm(x, y))


def coordinates(p, f):
    require(p.shape == (21, 10) and f.shape == (20, 10), "Calendar")
    return p[1:], p[:-1], f


def take(group, valid):
    require(np.asarray(valid).dtype == bool and valid.sum() >= 4, "Deletion support")
    return tuple(u[valid] for u in group)


def decomposition(group, i, j):
    """Initial normalization plus final-scale changes. Preserve all interactions."""
    p, prev, f = group
    g, b = p[:, i]-prev[:, i], f[:, i]-p[:, i]
    h, d = p[:, j]-prev[:, j], f[:, j]-p[:, j]
    dp, lag, df = [u[:, j]-u[:, i] for u in group]
    dg, db = dp-lag, df-dp
    den = norm(h, d)
    def dot(x, y):
        return float(center(x)@center(y)/den)
    terms = dict(reprice=dict(f=dot(g, df), minus_p=-dot(g, dp)),
                 window=dict(current=dot(dp, b), previous=-dot(lag, b)),
                 interaction=dict(current_f=dot(dp, df), minus_variance=-dot(dp, dp),
                                  minus_previous_f=-dot(lag, df), previous_spot=dot(lag, dp)))
    changes = {k: sum(v.values()) for k, v in terms.items()}
    levels = dict(initial=coefficient(g, b), ending=coefficient(h, d))
    levels.update(changes, rescale=dot(g, b)-levels["initial"])
    close(sum(levels[k] for k in TERMS)+levels["initial"], levels["ending"], 1.e-11)
    # Independent symmetric path allocates half of the interaction to either update.
    close(dot(dg, .5*(b+d)), changes["window"]+.5*changes["interaction"], 1.e-11)
    close(dot(.5*(g+h), db), changes["reprice"]+.5*changes["interaction"], 1.e-11)
    close(dot(g, db), changes["reprice"], 1.e-11)
    close(dot(dg, b), changes["window"], 1.e-11)
    levels.update(components=terms, fixed_growth=coefficient(g, d), fixed_basis=coefficient(h, b),
                  move_corr=coefficient(g, db) if np.ptp(db) else None,
                  normalization=float(den/(len(g)-1)))
    return levels


def path(group):
    p, prev, f = group
    g, b = p-prev, f-p
    days = [coefficient(x, y) for x, y in zip(g.T, b.T, strict=True)]
    spans = {title(i, j): decomposition(group, i, j) for i, j in SPANS+STEPS}
    # Adjacent raw covariance changes telescope, direct vs cross allocations are path dependent.
    scale = spans["1-10"]["normalization"]
    sequence = [spans[title(i, j)] for i, j in STEPS]
    terms = {k: [z[k]*z["normalization"]/scale for z in sequence] for k in TERMS[:3]}
    lifted = [sum(items) for items in zip(*terms.values(), strict=True)]
    d = spans["1-10"]
    close(sum(lifted), d["ending"]-d["initial"]-d["rescale"], 1.e-10)
    return dict(n=len(g), correlations=days, steps=lifted, step_parts=terms, spans=spans)


def ranges(arr):
    return [float(min(arr)), float(max(arr))]


def masks(n, length):
    """A raw level at t is used in growth rows t and t+1. No cross-month future outcome."""
    require(1 <= length <= n-5, "Unusable block")
    ix = np.arange(n)
    return [(ix < left) | (ix > left+length) for left in range(-1, n-length+1)]


def drop(group, length, tick=None):
    keep = masks(len(group[0]), length)
    ans = {}
    for i, j in SPANS[:4]:
        v = [decomposition(take(group, mask), i, j) for mask in keep]
        out = {k: ranges([row[k] for row in v]) for k in VALUES}
        for term in ["reprice", "window"]:
            for k in v[0]["components"][term]:
                out[k] = ranges([row["components"][term][k] for row in v])
        if tick is not None:
            values = [phase(take(group, mask), {k: q[mask] for k, q in tick.items()}, i, j)
                      for mask in keep]
            for k, a in enumerate(zip(*(vv["total"] for vv in values), strict=True)):
                out["clock_"+str(k)] = ranges(a)
        ans[title(i, j)] = out
    return dict(cases=len(keep), spans=ans)


def summary(group):
    valid = np.stack([np.isfinite(x).all(1) for x in group]).all(0)
    if valid.sum() < 4:
        return dict(n=int(valid.sum()), available=False)
    clean = take(group, valid)
    return dict(n=int(valid.sum()), available=True,
                spans={title(i, j): decomposition(clean, i, j) for i, j in SPANS[:4]})


def phase(group, tick, j, end):
    """Attribute futures repricing at fixed initial growth to changes within each trading day."""
    p, prev, f = group
    g = p[:, j]-prev[:, j]
    den = norm(p[:, end]-prev[:, end], f[:, end]-p[:, end])
    def score(z):
        return float(center(g)@center(z)/den)
    parts = []
    for a in range(j+1, end+1):
        seq = [f[:, a-1], tick["open"][:, a], tick["pre"][:, a], tick["post"][:, a],
               tick["preclose"][:, a], f[:, a]]
        parts.append([score(y-x) for x, y in zip(seq[:-1], seq[1:], strict=True)])
    x = np.array(parts).sum(0)
    close(float(sum(x)), score(f[:, end]-f[:, j]), 1.e-11)
    return dict(steps=parts, total=x.tolist())


def factor(group, control, i, j):
    """Does change in a second quote enter through the same or the differential term?"""
    p, prev, f = group
    g = p[:, i]-prev[:, i]
    den = norm(p[:, j]-prev[:, j], f[:, j]-p[:, j])
    def part(v):
        return float(center(g)@center(v)/den)
    x = control[:, j]-control[:, i]
    y = f[:, j]-f[:, i]
    out = dict(other=part(x), difference=part(y-x), combined=part(y))
    close(out["other"]+out["difference"], out["combined"], 1.e-12)
    return out



def leadership(group, leaders, i, j):
    """Within- and between-cohort decomposition on the original two denominators."""
    require(leaders.dtype == bool and leaders.any() and not leaders.all(), "Need two cohorts")
    p, prev, f = group
    g, b = p[:, i]-prev[:, i], f[:, i]-p[:, i]
    h, d = p[:, j]-prev[:, j], f[:, j]-p[:, j]
    den0, den1 = norm(g, b), norm(h, d)

    def products(x, y):
        def within(sel):
            return center(x[sel])@center(y[sel])
        between = sum(sel.sum()*(x[sel].mean()-x.mean())*(y[sel].mean()-y.mean())
                      for sel in (leaders, ~leaders))
        v = np.array([within(leaders), within(~leaders), between])
        close(float(v.sum()), float(center(x)@center(y)), 1.e-12)
        return v

    def parts(x, y):
        return (products(x, y)/den1).tolist()

    out = dict(initial=(products(g, b)/den0).tolist(), reprice=parts(g, d-b), window=parts(h-g, b),
               interaction=parts(h-g, d-b), rescale=(products(g, b)*(1/den1-1/den0)).tolist(),
               ending=parts(h, d))
    check_leadership(out, decomposition(group, i, j))
    return out


def check_leadership(terms, reference):
    require(list(terms) == VALUES, "Decomposition order")
    for k in VALUES:
        close(sum(terms[k]), reference[k], 1.e-11)
    for i in range(3):
        close(sum(terms[k][i] for k in VALUES[:-1]), terms["ending"][i], 1.e-11)


def extension(group, morning):
    """Fixed day-three growth. How much spot movement follows the sixth session?"""
    p, prev, f = group
    g = p[:, 2]-prev[:, 2]
    den = norm(p[:, 5]-prev[:, 5], f[:, 5]-p[:, 5])
    df = f[:, 5]-f[:, 2]
    db = df-(p[:, 5]-p[:, 2])
    def cov(v):
        return float(center(g)@center(v)/den)
    delta = cov(db)
    out = {"reprice": delta}
    for k in range(6, 10):
        rest = p[:, k]-p[:, 5]
        out["spot_"+str(k+1)] = cov(rest)
        out["remaining_"+str(k+1)] = cov(db-rest)
        close(cov(rest)+cov(db-rest), delta, 1.e-12)
    for name, x in [("db", db), ("df", df), ("late", f[:, 5]-morning[:, 5])]:
        out[name+"_next"] = coefficient(x, p[:, 6]-p[:, 5])
        out[name+"_later"] = coefficient(x, p[:, 9]-p[:, 6])
    return out


def extension_checks(group, morning):
    full = extension(group, morning)
    n = len(group[0])
    past = np.arange(n) < n-1
    out = dict(full=full, through_july=extension(take(group, past), morning[past]), deletes={})
    for length in [1, 3]:
        v = [extension(take(group, k), morning[k]) for k in masks(n, length)]
        out["deletes"][str(length)] = {k: ranges([row[k] for row in v]) for k in full}
    return out
