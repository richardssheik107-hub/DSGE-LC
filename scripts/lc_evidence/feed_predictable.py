"""A sharp within-window bound with arbitrary predictable quotes and martingale errors.

Uses simple returns for an exact price-unit decomposition. The observations are
finite records, not expected moments, and the bound is not a significance test.
"""
import argparse
from pathlib import Path

import numpy as np

from . import feed_endpoint as ep
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory, read,
                     require, rows, write_json)

ce, ct = ep.ce, ep.ct
OUT = VERIFY / "lc_evidence_feed_predictable_20261223.json"
FILES = [*ep.FILES, ep.OUT, Path(__file__).resolve()]
PLAN = dict(samples=ep.PLAN["slice"], terminal=ep.PLAN["endpoints"], quote=ep.PLAN["quotes"],
            policies=ce.PLAN["groups"], formulation="Simple returns. Null is forecast error with zero "
            "conditional mean in nested information. No restriction on predictable dynamics. "
            "Counterexample prices match three centered second moments only; no structural calibration.")


def envelope(n):
    i = np.arange(1, n+1)
    return (n/i-1)/(n-1)


def quantify(b, y):
    b, e = b-b.mean(), (y-b)-(y-b).mean()
    bb, be, ee = np.cov([b, e])[np.array([0, 0, 1]), np.array([0, 1, 1])]
    u = -be / np.sqrt(bb*ee)
    k = envelope(len(y))
    gain, loss = np.maximum(k-u*u, 0.), np.maximum(u*u-k, 0.)
    require(0. < abs(u) < 1. and gain.sum() > 0., "Interior data")
    scale = max(1., float(loss.sum()/gain.sum()))
    ratio = np.sqrt(k.mean())
    floor = max(0., abs(u)*np.sqrt(1.-ratio**2) - ratio*np.sqrt(1.-u**2))
    return dict(bb=float(bb), be=float(be), ee=float(ee), u=float(u), equal=float(ratio),
                first_positions=(np.flatnonzero(gain > 0.)+1).tolist(), variance_factor=scale,
                unexplained=float(floor))


def reproduce(n, r):
    """Independent signed innovations and an adapted triangular quote attain the envelope.

    Match all three *expected centered* second moments. A predetermined orthogonal
    random component supplies any excess quote dispersion in the slack case.
    """
    k = envelope(n)
    v = np.where(k > r["u"]**2, r["variance_factor"], 1.)
    v *= r["ee"]/v.mean()
    H = np.eye(n) - 1./n
    E = np.diag(np.sqrt(v))
    U = np.tril(np.ones((n, n)), -1) @ np.diag(np.sqrt(v) / np.arange(1, n+1))
    def inner(x, y):
        return float(np.sum((H @ x)*(H @ y))/(n-1))
    close(inner(U, U), -inner(U, E), 1.e-12)
    close(inner(U, U)/inner(E, E), float(k @ v / v.sum()), 1.e-12)
    B = U*(r["be"]/inner(U, E))
    diff = r["bb"] - inner(B, B)
    require(diff >= -1.e-12 and not np.triu(B).any(), "Forecast chronology")
    extra = np.arange(n, dtype=float)[:, None]
    extra *= np.sqrt(max(0., diff)/inner(extra, extra))
    B = np.column_stack([B, extra])
    E = np.column_stack([E, np.zeros(n)])
    for a, b in [(inner(B, B), r["bb"]), (inner(E, E), r["ee"]), (inner(B, E), r["be"])]:
        close(a, b, 1.e-12)
    require(abs(B*E).max() == 0., "Predictability")
    require(abs(B+E).sum(axis=1).max() < 1., "Positive gross return in witness")
    return B, E


def observations(contracts):
    data = rows(contracts/"contracts.csv", read(ct.OUT)["local_sha256"]["contracts.csv"])
    require(len(data) == 20, "Same contracts")
    out = {}
    for w, (a, b) in PLAN["samples"].items():
        def col(k):
            return np.array([float(t[k]) for t in data[a:b]])
        for unit in ("real", "nominal"):
            scale = col("before_cpi") / col("end_cpi") if unit == "real" else 1.
            for start in PLAN["quote"]:
                basis = col(start)/col("spot10") - 1.
                for end in PLAN["terminal"]:
                    y = scale*col(end)/col("spot10") - 1.
                    key = "/".join([w, unit, start, end])
                    rec = out[key] = quantify(basis, y)
                    reproduce(len(y), rec)
    return out


def frozen(root, name, record):
    path = root/"成组反号"/name
    require(record["passed"] and digest(path/"audit.json") == record["archive"], "Provenance")
    raw = rows(path/"rows.csv", record["local"]["rows.csv"])
    grid = sorted(raw, key=lambda r: (r["tag"], int(r["path"]), int(r["t"])))
    expected = [(tag, i, t, k) for tag, tape in ce.stream.fs.tapes()
                for i, row in enumerate(tape) for t, k in enumerate(row)]
    require(len(grid) == 128*69 and all((r["tag"], int(r["path"]), int(r["t"]), int(r["sign"])) == s
            and r["valid"] == "True" for r, s in zip(grid, expected, strict=True)), "Complete tapes")
    p, f, mu, prem = (np.array([float(r[k]) for r in grid]).reshape(128, 69)
                      for k in ("spot", "forward", "forecast", "premium"))
    close(abs(mu - f - prem).max(), 0., 1.e-12)
    out = {}
    for w, (lo, hi) in ce.qa.PERIODS.items():
        def scaled(u):
            z = u/p[:, lo:hi]
            return z - z.mean(axis=1, keepdims=True)
        u = p[:, lo+1:hi+1]
        err = scaled(u - f[:, lo:hi])
        news = scaled(u - mu[:, lo:hi])
        shadow = scaled(prem[:, lo:hi])
        close(abs(news + shadow - err).max(), 0., 1.e-12)
        ratio = np.linalg.norm(shadow, axis=1) / np.linalg.norm(err, axis=1)
        out[w] = dict(n=len(ratio), pooled=float(np.linalg.norm(shadow)/np.linalg.norm(err)),
                      median=float(np.median(ratio)), maximum=float(ratio.max()),
                      low=float(ratio.min()), level_mean=float(prem[:, lo:hi].mean()))
    return out


def validate(v):
    check_hashes(v, FILES)
    require(v["plan"] == PLAN and len(v["evidence"]) == 48 and
            list(v["frozen"]) == list(PLAN["policies"]), "Scope")
    for key, item in v["evidence"].items():
        w, unit, start, end = key.split("/")
        require(unit in ("real", "nominal") and start in PLAN["quote"] and end in PLAN["terminal"], "Input")
        a, b = PLAN["samples"][w]
        reproduce(b-a, item)
        close(item["u"], -item["be"]/np.sqrt(item["bb"]*item["ee"]))
        k = envelope(b-a)
        close(item["equal"], np.sqrt(k.mean()))
        d = k - item["u"]**2
        close(item["variance_factor"], max(1., -d[d < 0].sum()/d[d > 0].sum()))
        require(item["first_positions"] == (np.flatnonzero(d > 0)+1).tolist(), "Date ordering")
    for group in v["frozen"].values():
        require(list(group) == list(ce.qa.PERIODS), "Windows")
        for z in group.values():
            require(z["n"] == 128 and 0 <= z["low"] <= z["median"] <= z["maximum"]
                    and z["low"] <= z["pooled"] <= z["maximum"], "Forecast variation")
    return v


def run(root, contracts, out):
    private_directory(out)
    stream = read(ce.stream.OUT)
    check_hashes(stream, ce.stream.FILES)
    v = dict(plan=PLAN, sha256_lf=fingerprints(FILES), evidence=observations(contracts),
             frozen={k: frozen(root, k, q) for k, q in stream["cases"].items()})
    summary = [dict(key=k, u=q["u"], limit=q["equal"], minimum=q["variance_factor"])
               for k, q in v["evidence"].items()]
    return finish(out, validate(v), {"forecast.csv": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("root", "contracts", "out"):
        parser.add_argument("--"+k, type=Path, required=True)
    parser.add_argument("--publish", action="store_true")
    cli = parser.parse_args()
    result = run(cli.root, cli.contracts, cli.out)
    if cli.publish:
        write_json(OUT, result)
