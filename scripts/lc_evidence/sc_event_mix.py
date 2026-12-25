"""#313. Separate actual changes from matched level effects on the saved 296/300 nodes."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import sc_notice_read as nr
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

er = nr.sn.er
DOC = ROOT/"references/lc_evidence_sc_event_mix_20261225.json"
OUT = VERIFY/DOC.name
FILES = [er.OUT, nr.OUT, DOC, Path(__file__).resolve()]
PLAN = read(DOC)
FIELDS, EVENTS, WHEN = PLAN["fields"], PLAN["events"], PLAN["timings"]
N = PLAN["support"]["n"]
EPS = PLAN["direction_floor"]
LIMIT = PLAN["numerics"]
SHOCK = np.array(list(product((-1., 1.), repeat=4)))*[.0025, .01, .01, .01]


def parents():
    a = er.validate(read(er.OUT))
    b = nr.validate(read(nr.OUT))
    require(EVENTS == b["plan"]["design"]["cases"] and len(SHOCK)**2 == N
            and a["plan"]["event"]["controls"] == list(range(0, 16, 2)), "Event tree")
    for event, label in EVENTS.items():
        cal = a["plan"]["event"]["calendars"][label]
        require(cal == [[0, None], PLAN["scenarios"].get(event, [0, None])], "Same event month")
        for item in [*a["audit"][label], *b["audit"][event]]:
            require(item["failed"] == 0 and item["peak"] <= LIMIT["raw"] and item["floor"] > 0.
                    and item.get("cash", item.get("settlement")) <= LIMIT["cash"], "Upstream failures")
    return a, b


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0., atol=LIMIT["identities"], equal_nan=False)


def block(z, t, rec):
    def take(k):
        return z[f"t{t}_"+k]
    u = take("state")
    n = 2*16**t
    peak = np.max(abs(take("raw")), axis=1)
    margin, cash = take("floor"), take("settlement")
    require(u.shape == (n, 27) and np.isfinite(u).all() and rec["n"] == n and not take("flags").any()
            and rec["peak"] == peak.max() <= LIMIT["raw"] and rec["floor"] == margin.min() > 0.
            and rec["cash"] == cash.max() <= LIMIT["cash"], "All saved rows must pass")
    v = np.column_stack([take("q_sc"), take("q_mica")+take("q_salt"), take("spot"), take("q"),
                         take("inv"), take("physical"), 1.+take("reserve")])
    require(v.shape == (n, len(FIELDS)) and v.min() > 0. and np.isfinite(v).all(), "Positive levels")
    close(v[:, 3], v[:, 0]+v[:, 1])
    close(v[:, 5], v[:, 4]+take("client")+take("earmarked"))
    close(v[:, 6], 1.+u[:, 25]+take("arrivals")-take("use"))
    return u, v


def read_tree(archive, notice, s, old, news):
    a, b = archive/str(s), notice/str(s)
    require(digest(a/"audit.json") == old and digest(b/"audit.json") == news["archive"]
            and news["sign"] == s, "Original audit signatures")
    rec, report = read(a/"audit.json"), read(b/"audit.json")
    require(report["meta"]["source"] == old and rec["meta"]["input"]["sign"] == s, "Paired archives")
    data = {}
    for event, label in EVENTS.items():
        file = a/(label+".npz")
        check = rec["cases"][label]
        require(digest(file) == check["sha"], "Pre-announced archive")
        with np.load(file, allow_pickle=False) as z:
            x, start = block(z, 0, check["result"][0])
            y, end = block(z, 1, check["result"][1])
        if event == "base":
            first, baseline, second = x, start, y
        np.testing.assert_array_equal(x, first)
        close(x[:, :4], SHOCK[s:s+2])
        np.testing.assert_array_equal(y[:, :4], second[:, :4])
        mu = x[:, :4]*[.8, .75, .70, .8]
        mu[:, 0] += 2.*(x[:, 0]-x[:, 23])+x[:, 24]
        close(y[:, :4].reshape(2, 16, 4), mu[:, None, :]+SHOCK)
        close(y[:, [4, 18, 25]], np.repeat(start[:, [3, 4, 6]]-[0., 0., 1.], 16, axis=0))
        data["announced", event] = np.stack((start.repeat(16, 0), end), axis=1)
        file = b/(event+"_check.npz")
        key = file.with_suffix(".json")
        require(digest(key) == report["records"][event], "Surprise audit")
        r = read(key)
        require(r["tag"] == event and r["sha"] == digest(file), "Surprise archive")
        with np.load(file, allow_pickle=False) as z:
            y, result = block(z, 1, r["result"][0])
        np.testing.assert_array_equal(y, second)
        data["surprise", event] = np.stack((baseline.repeat(16, 0), result), axis=1)
    return data


def load(archive, notice):
    a, b = parents()
    pieces = [read_tree(archive, notice, 2*i, h, r)
              for i, (h, r) in enumerate(zip(a["hashes"], b["records"], strict=True))]
    series = {k: np.concatenate([v[k] for v in pieces]) for k in product(WHEN, EVENTS)}
    for x in series.values():
        require(x.shape == (N, 2, len(FIELDS)), "Full joint support")
        # Slack collateral implies four equal outcomes per pair of noncollateral signs.
        parent = np.arange(16)//2*2
        idx = (parent[:, None]*16+parent).ravel()
        close(x, x[idx])
    gap = float(np.max(abs(series["surprise", "base"]-series["announced", "base"])))
    require(gap <= LIMIT["placebo"], "No-event agreement")
    return series, gap


def signs(x, eps):
    return np.where(abs(x) <= eps, 0, np.sign(x)).astype(int)


def count(x):
    return np.bincount(x+1, minlength=3).tolist()


def changes(x):
    return np.log(x[:, 1])-np.log(x[:, 0])


def summarize(x, y, ref=None):
    # x and y are the actual numerator and comparator levels at each matched node.
    z = np.log(x)-np.log(y) if ref is not None else x-y
    s = signs(z, EPS)
    fields, pairs = {}, {}
    for i, key in enumerate(FIELDS):
        fields[key] = dict(count=count(s[:, i]), mean=float(z[:, i].mean()),
                           sensitivity=[count(signs(z[:, i], e)) for e in PLAN["sensitivity"]],
                           min_abs=float(abs(z[:, i]).min()),
                           delta=float(x[:, i].mean()-y[:, i].mean()),
                           pct=float((x[:, i].mean()/y[:, i].mean()-1.)*100.))
    for a, b in PLAN["pairs"]:
        i, j = FIELDS.index(a), FIELDS.index(b)
        u, v = z[:, i], z[:, j]
        corr = None
        if min(u.std(), v.std()) > EPS:
            corr = float(np.corrcoef(u, v)[0, 1])
        d = s[:, i]*s[:, j]
        k = int(np.sum(d < 0))
        pairs[a+"_"+b] = dict(opposite=k, share=k/N, flat=int((d == 0).sum()), corr=corr,
                               sensitivity=[int(np.sum(signs(u, e)*signs(v, e) < 0))
                                            for e in PLAN["sensitivity"]])
    m = dict(fields=fields, pairs=pairs)
    if ref is not None:
        # Rows = no-event relationship, columns = current one. -1,0,+1 order.
        t = signs(ref, EPS)
        old = t[:, 0]*t[:, 1]
        new = s[:, 0]*s[:, 1]
        m["transition"] = np.bincount((old+1)*3+new+1, minlength=9).reshape(3, 3).tolist()
        m["relative"] = float((z[:, 0]-z[:, 1]).std()/z[:, 3].std()) if z[:, 3].std() > EPS else None
        # Ex post translation check only, never substituted for an equilibrium observation.
        def opposite(a):
            return signs(a[:, 0], EPS)*signs(a[:, 1], EPS) < 0
        centered = z-z.mean(0)
        shifted = opposite(ref+(z-ref).mean(0))
        m["exploratory"] = dict(centered=int(opposite(centered).sum()), shifted=int(shifted.sum()),
                                disagreements=int(np.sum(shifted != (new < 0))))
    return m


def run(archive, notice, out):
    values, gap = load(archive, notice)
    results, table = [], []
    for timing, event in product(WHEN, EVENTS):
        y = values[timing, event]
        base = values[timing, "base"]
        log_growth = changes(y)
        record = dict(timing=timing, event=event, growth=summarize(y[:, 1], y[:, 0], changes(base)))
        if event != "base":
            record["effect"] = summarize(y[:, 1], base[:, 1])
        results.append(record)
        for k in range(N):
            row = dict(timing=timing, event=event, first=k//16, second=k % 16)
            series = dict(t0=y[k, 0], t1=y[k, 1], growth=log_growth[k], opening=y[k, 0]-base[k, 0],
                          effect=y[k, 1]-base[k, 1])
            for name, fields in series.items():
                row.update({name+"_"+key: val for key, val in zip(FIELDS, fields, strict=True)})
                if name in ("growth", "effect"):
                    row.update({name+"_sign_"+key: val for key, val in zip(FIELDS, signs(fields, EPS), strict=True)})
            table.append(row)
    result = validate(dict(sha256_lf=fingerprints(FILES), plan=PLAN, placebo=gap, cases=results))
    private_directory(out)
    return finish(out, result, {"nodes.csv": table})


def validate(v):
    check_hashes(v, FILES)
    parents()
    require(v["plan"] == PLAN and 0 <= v["placebo"] <= LIMIT["placebo"]
            and [(r["timing"], r["event"]) for r in v["cases"]] == list(product(WHEN, EVENTS)),
            "Fixed support and event order")
    for r in v["cases"]:
        require(("effect" in r) == (r["event"] != "base"), "Only genuine contrasts")
        for k in ("growth", "effect"):
            if k not in r:
                continue
            m = r[k]
            require(list(m["fields"]) == FIELDS and list(m["pairs"]) == ["_".join(p) for p in PLAN["pairs"]],
                    "Outcomes and pairs")
            for d in m["fields"].values():
                require(len(d["count"]) == 3 and sum(d["count"]) == N and min(d["count"]) >= 0
                        and np.isfinite([d["mean"], d["delta"], d["pct"]]).all(), "All directions")
                a, b = d["sensitivity"]
                require(0 <= a[1] <= d["count"][1] <= b[1] <= N and sum(a) == sum(b) == N
                        and (d["min_abs"] <= EPS) == bool(d["count"][1]), "Flat region")
                if k == "effect":
                    close(d["mean"], d["delta"])
            for p in m["pairs"].values():
                n = p["opposite"]
                require(0 <= n <= n+p["flat"] <= N and p["share"] == n/N
                        and 0 <= p["sensitivity"][1] <= n <= p["sensitivity"][0] <= N
                        and (p["corr"] is None or abs(p["corr"]) <= 1.+1.e-12), "Counts and correlations")
        mat = np.asarray(r["growth"]["transition"])
        p = r["growth"]["pairs"]["sc_other"]
        t = r["growth"]["exploratory"]
        require(all(0 <= n <= N for n in t.values()) and
                abs(t["shifted"]-p["opposite"]) <= t["disagreements"], "Exploratory counts")
        require(mat.shape == (3, 3) and mat.min() >= 0 and mat.sum() == N
                and mat[:, 0].sum() == p["opposite"] and mat[:, 1].sum() == p["flat"],
                "No substitutions or excluded nodes")
    return v


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("archive", "notice", "out"):
        parser.add_argument("--"+k, type=Path, required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    v = run(args.archive, args.notice, args.out)
    if args.publish:
        write_json(OUT, v)
