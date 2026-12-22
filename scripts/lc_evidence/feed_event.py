"""Calendar diagnostic: a single ex-post high-variance month versus all late arrivals.

Keep the physical first-order response of each independent release. This tests
second-moment accounting only. Neither the time-dependent financial portfolio
nor welfare nor a nonlinear policy is obtained under these alternate laws.
"""
import argparse
from pathlib import Path

import numpy as np

from . import feed_shift as shift, feed_levels as lev
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     read, require, write_json)

ff, st, fr, qa = lev.ff, lev.st, lev.fr, lev.qa
FILES = list(dict.fromkeys([*lev.FILES, lev.OUT, *shift.FILES, shift.OUT, Path(__file__).resolve()]))
OUT = VERIFY / "lc_evidence_feed_event_20261223.json"
SETS = {"roll": [qa.F, qa.L, qa.B], "quote": [qa.F, qa.L, qa.B, qa.PB, qa.FB],
        "physical": [qa.F, qa.L, qa.B, qa.PB, qa.FB, qa.Q, qa.PQ, qa.R],
        "weekly": [qa.F, qa.L, qa.B, qa.PB, qa.FB, qa.Q, qa.PQ, qa.R, qa.PS, qa.QS, qa.S]}
DATES = {"fixed": [], "august": [67], "july_august": [66, 67], "may_september": [64, 65, 66, 67, 68]}
PLAN = dict(window="extended", source="common_last", slot=10, dates=DATES, targets=SETS,
            description="Baseline date-invariant nonnegative variance plus independent nonnegative excess "
                        "in specified months. Same 99 responses. No upper bound on excess. "
                        "Selected after reading endpoints. No date removed, identification or pricing claim.")


def by_date(y):
    """Compute the centered contribution matrix *per arrival*, retaining last future-only shock."""
    lo, hi = qa.PERIODS["extended"]
    n = hi-lo
    arrival = np.arange(hi + 1)
    date = np.arange(lo, hi)
    age = date[:, None] - arrival[None, :]
    def at(k, delay):
        z = age + delay
        return np.where((z >= 0)[:, :, None], y[z, :, k], 0.)
    def diff(k, delay=0):
        return at(k, delay) - at(k, delay-1)
    vec = np.stack([diff(0), diff(1), diff(2), at(4, 0) - at(0, 0), diff(0, 1), diff(0, -1),
                    diff(11) - diff(10)], axis=-1)
    vec -= vec.mean(axis=0, keepdims=True)
    products = [(k, k) for k in range(7)] + fr.am.jd.PAIRS
    return np.stack([np.sum(vec[..., i] * vec[..., j], axis=0) / (n-1) for i, j in products], axis=-1)


def program(A, t, ids):
    scale = {j: t[j] for j in range(7)}
    scale.update({k+7: np.sqrt(t[i]*t[j]) for k, (i, j) in enumerate(fr.am.jd.PAIRS)})
    # Use total power, not current price variance: a September arrival affects F alone.
    mass = np.sum(A[:, :7], axis=1)
    keep = mass > 0
    require(np.all(A[~keep] == 0), "Unaccounted response")
    g = A[keep] / mass[keep, None]
    m = (g[:, ids] - t[None, ids]*g[:, :1]) / np.array([scale[k] for k in ids])
    return (np.r_[np.zeros(len(g)), 1.], np.column_stack([np.vstack([m.T, -m.T]), -np.ones(2*len(ids))]),
            np.zeros(2*len(ids)), np.r_[g[:, 0], 0.][None], np.ones(1))


def calendars(stock):
    data = stock["sessions"]["extended"]["common_last"]
    out = []
    for row in data:
        t = np.asarray(row)
        out.append(dict(one=float(max((t[qa.P]-t[qa.B])/t[qa.L], (t[qa.F]-t[qa.B])/t[qa.P])),
                        two=float((t[qa.F]-t[qa.B])/t[qa.L])))
    return out


def screen(rec, g, t, new):
    for name, dates in DATES.items():
        mix = np.vstack([g, *(rec["extra"][str(i)] for i in dates)])
        if new:
            rec["results"][name] = {}
        found = rec["results"][name]
        last = -1.
        for label, ids in SETS.items():
            prob = program(mix, t, ids)
            if new:
                found[label] = ff.result(*prob)
            ff.assess(found[label], *prob)
            require(found[label]["value"] >= last-1.e-8, "Nested targets")
            last = found[label]["value"]
    for label in SETS:
        scores = [rec["results"][date][label]["value"] for date in DATES]
        require(np.max(np.diff(scores)) < 1.e-8, "Nested scenarios")


def calculate(v, new):
    check_hashes(v, FILES)
    data, src, _ = ff.sources()
    ref = read(st.OUT)
    check_hashes(ref, st.FILES)
    require(qa.PERIODS["extended"] == [53, 68] and v["plan"] == PLAN and v["calendar"] == calendars(data),
            "Calendar changed")
    log = []
    for key in fr.CASES:
        g, t = lev.scale.data(key, "extended", ref, data, src)
        if new:
            a = fr.fa.Access(*fr.CASES[key])
            _, y = fr.solve(a, fr.derivatives(a), fr.forcing())
            _, _, z = st.solve(a)
            q = by_date(np.concatenate([np.delete(y[:, :, :13], 3, axis=1), z[:, :, :13]], axis=1))
            close(abs(q.sum(0) - g).max(), 0., 1.e-11)
            v["cases"][key] = dict(extra={str(i): q[i].tolist() for i in DATES["may_september"]}, results={})
        r = v["cases"][key]
        last = np.array(r["extra"]["68"])
        require(last[:, qa.F].max() > 0 and not np.delete(last, qa.F, axis=1).any(), "Only September return")
        screen(r, g, t, new)
        for k, table in r["results"].items():
            log.append(dict(design=key, timing=k, **{f: rec["value"] for f, rec in table.items()}))
        if new:
            print(key, log[-1]["weekly"], flush=True)
    require(list(v["cases"]) == list(fr.CASES), "Designs")
    return log


def validate(v):
    calculate(v, False)
    return v


def run(out):
    private_directory(out)
    v = dict(sha256_lf=fingerprints(FILES), plan=PLAN, calendar=calendars(ff.sources()[0]), cases={})
    log = calculate(v, True)
    return finish(out, validate(v), {"timing.csv": log})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--publish", action="store_true")
    cfg = p.parse_args()
    report = run(cfg.out)
    if cfg.publish:
        write_json(OUT, report)
