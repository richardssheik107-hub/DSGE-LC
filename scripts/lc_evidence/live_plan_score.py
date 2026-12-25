"""Real-time forecast comparisons. Only the next release supplies the survey target."""

from dataclasses import dataclass
from math import exp, log, sqrt
from statistics import fmean, median

from .emp_steel_timing_source import days, shift
from .record import close, require


@dataclass(frozen=True)
class Box:
    """Log value and closed display-precision bounds. Dependency can only widen the bounds."""
    mid: float
    lo: float
    hi: float

    def __post_init__(self):
        require(self.lo <= self.mid <= self.hi, "Reversed interval")

    def __add__(self, b):
        return Box(self.mid+b.mid, self.lo+b.lo, self.hi+b.hi)

    def __sub__(self, b):
        return Box(self.mid-b.mid, self.lo-b.hi, self.hi-b.lo)

    def scale(self, k):
        require(k >= 0, "Nonnegative scale")
        return Box(self.mid*k, self.lo*k, self.hi*k)


def logged(x, half=0):
    x, half = float(x), float(half)
    require(x > half >= 0, "Positive quantity")
    return Box(log(x), log(x-half), log(x+half))


def middle(values):
    samples = list(values)
    require(samples, "No past observations")
    return Box(*(median(getattr(x, k) for x in samples) for k in ("mid", "lo", "hi")))


@dataclass(frozen=True)
class Issue:
    """Single dated bulletin. No future survey observation or ex post quality flags."""
    month: str
    stamp: str
    prior: Box
    planned: Box

    @property
    def calendar(self):
        return logged(days(self.month)/days(shift(self.month, -1)))

    @property
    def daily(self):
        return self.planned - self.prior - self.calendar


def completed(history):
    past, misses = [], []
    for a, b in zip(history, history[1:]):
        require(a.stamp < b.stamp and shift(a.month, 1) == b.month, "Gap or reversed clock")
        past.append(b.prior - a.prior - a.calendar)
        misses.append(b.prior - a.planned)
    return middle(past), middle(misses)


def before(history, target):
    """Archive through yesterday's last available bulletin, never today's Q_{t-1}."""
    prev = history[-1]
    require(shift(prev.month, 1) == target, "Missing previous bulletin")
    d = logged(days(target) / days(prev.month))
    mu = middle(x.daily for x in history)
    mg, me = completed(history)
    return dict(m_g=mg, m_u=mu, m_e=me,
                prior_q=prev.prior + prev.calendar + d + mg.scale(2),
                prior_plan=prev.planned + d + me + mu)


def at_issue(history, current):
    """Add a co-released previous realization and current plan. Excludes Q_t by construction."""
    state = before(history, current.month)
    hg, he = completed([*history, current])
    flat = current.prior
    pace = flat + current.calendar
    usual = pace + state["m_u"]
    plan = current.planned
    previous = flat - history[-1].planned - state["m_e"]
    news = current.daily - state["m_u"]
    change = plan - history[-1].planned
    known = current.calendar + state["m_u"] + state["m_e"]
    close((known + previous + news).mid, change.mid)
    close((plan - state["prior_plan"]).mid, (news + previous).mid)
    forecasts = dict(prior_q=state["prior_q"], prior_plan=state["prior_plan"], flat=flat,
                     pace=pace, trend=pace+hg, usual=usual, plan=plan, corrected=plan+he,
                     half=(usual+plan).scale(0.5))
    components = dict(calendar=current.calendar, u=current.daily, m_g=state["m_g"], m_u=state["m_u"],
                      m_e=state["m_e"], h_g=hg, h_e=he, change=change, known=known, previous=previous,
                      update=news, combined=plan-state["prior_plan"])
    return forecasts, components


def gain_bounds(y, benchmark, plan):
    """Bounds on |y-benchmark|-|y-plan| under independent interval relaxations.

    The same y is used for both forecasts. Minimize distance to the first interval
    minus the largest distance to the second. On each piece of the first distance
    this is concave in y. A minimum is at an endpoint of that piece. Swap for max.
    """
    def lower(a, b):
        points = [y.lo, y.hi] + [p for p in (a.lo, a.hi) if y.lo < p < y.hi]
        return min(max(a.lo-p, 0., p-a.hi) - max(abs(p-b.lo), abs(p-b.hi)) for p in points)
    return lower(benchmark, plan), -lower(plan, benchmark)


def score(target, reports, parts, actual):
    """Only now is the bulletin reporting target production used."""
    errors = []
    plan = reports["plan"]
    final = dict(parts, g=actual-reports["pace"], e=actual-plan, realized=actual-reports["usual"])
    close(final["g"].mid, (final["u"] + final["e"]).mid)
    close((final["realized"]-final["update"]).mid, final["e"].mid)
    for method, f in reports.items():
        delta = 100*(f.mid-actual.mid)
        gain = abs(delta)-100*abs(actual.mid-plan.mid)
        lo, hi = gain_bounds(actual, f, plan) if method != "plan" else (0., 0.)
        require(100*lo-1e-9 <= gain <= 100*hi+1e-9, "Point estimate outside bounds")
        errors.append(dict(target=target, method=method, forecast_t=exp(f.mid), low_t=exp(f.lo),
                           high_t=exp(f.hi), reported_t=exp(actual.mid), signed_log_pp=delta,
                           absolute_t=abs(exp(f.mid)-exp(actual.mid)), gain=gain,
                           gain_lo=100*lo, gain_hi=100*hi))
    detail = {f"{tag}_{v}": 100*getattr(value, v) for tag, value in final.items()
              for v in ("mid", "lo", "hi")}
    return errors, detail


def subgroup(row, name):
    if name == "all":
        return True
    if name in ("first", "new"):
        return row["block"] == name
    if name == "direct":
        return row["direct"] == 1
    if name == "direct_clean":
        return row["direct"] == 1 and not row["flags"]
    if name == "before_month":
        return row["forecast"][:7] < row["target"]
    if name == "in_month":
        return row["forecast"][:7] == row["target"]
    raise ValueError("Unknown group")


def losses(batch):
    n = len(batch)
    require(n > 1, "Require plural scores")
    signed = [r["signed_log_pp"] for r in batch]
    gains = [r["gain"] for r in batch]
    win = sum(x>1e-9 for x in gains)
    loss = sum(x< -1e-9 for x in gains)
    drop = [(sum(gains)-x)/(n-1) for x in gains]
    return dict(mae=fmean(map(abs, signed)), rmse=sqrt(fmean(x*x for x in signed)),
                bias=fmean(signed), mae_t=fmean(x["absolute_t"] for x in batch),
                plan_gain=fmean(gains), plan_wins=win, ties=n-win-loss, plan_losses=loss,
                sure_wins=sum(x["gain_lo"]>1e-9 for x in batch),
                sure_losses=sum(x["gain_hi"]< -1e-9 for x in batch),
                outer=[fmean(x[k] for x in batch) for k in ("gain_lo","gain_hi")],
                drop_one=[min(drop),max(drop)])


def aggregate(members, errors, methods):
    by_method = {k:losses([x for x in errors if x["method"] == k and x["target"] in members])
                 for k in methods}
    xy = [(v["update_mid"], v["realized_mid"]) for v in members.values()]
    scale = fmean(x*x for x,y in xy)
    good = 2*fmean(x*y for x,y in xy)
    close(good-scale, by_method["usual"]["rmse"]**2-by_method["plan"]["rmse"]**2)
    return dict(n=len(xy), methods=by_method, twice_cross=good, update_square=scale,
                mse_gain=good-scale, same=sum(x*y>1e-10 for x,y in xy),
                different=sum(x*y< -1e-10 for x,y in xy))
