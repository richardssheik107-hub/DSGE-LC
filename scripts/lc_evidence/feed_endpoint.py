"""Compare the demeaning diagnostic across the four available contract endpoints."""
import argparse
import math
from pathlib import Path

import numpy as np

from . import feed_centering as ce
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory, read, require,
                     rows, write_json)

ct = ce.ff.ch.ct
OUT = VERIFY / "lc_evidence_feed_endpoint_20261223.json"
FILES = list(dict.fromkeys([*ce.FILES, ce.OUT, *ct.FILES, ct.OUT, Path(__file__).resolve()]))
PLAN = dict(slice=ce.ff.ch.PLAN["samples"], quotes=["close10", "settle10"],
            endpoints=["expiry_spot", "vwap", "weighted_spot", "delivery_spot"],
            meaning="Real (current-to-expiry CPI) and nominal changes. Fixed convex combinations "
                    "of log levels only. No inference about which terminal price an agent forecasts.")


def bernstein(q):
    """Power coefficients in ascending order to Bernstein controls on [0,1]."""
    n = len(q) - 1
    return [sum(float(q[k]) * math.comb(i, k) / math.comb(n, k) for k in range(i+1))
            for i in range(n+1)]


def prove(b0, b1, r, c):
    center = lambda x: x - x.mean()
    B = np.stack([center(b0), center(b1 - b0)])
    E = np.stack([center(r - b0), -B[1]])
    def dot(x, y):
        return np.array([x[0] @ y[0], x[0] @ y[1] + x[1] @ y[0], x[1] @ y[1]])
    num = -dot(B, E)
    bb, ee = dot(B, B), dot(E, E)
    rel = np.convolve(num, num) - c*c*np.convolve(bb, ee)
    # Normalize by positive endpoint-zero norms, removing all per-period price levels.
    return dict(orientation=bernstein(num / math.sqrt(bb[0]*ee[0])),
                separation=bernstein(rel / (bb[0]*ee[0])))


def validate(v):
    check_hashes(v, FILES)
    prior = read(ce.OUT)
    check_hashes(prior, ce.FILES)
    require(v["plan"] == PLAN and list(v["windows"]) == list(PLAN["slice"]), "Plan")
    for key, g in v["windows"].items():
        a, b = PLAN["slice"][key]
        close(g["limit"], ce.bound(b-a, False))
        if key in prior["data"]:
            close(g["real"]["expiry_spot"]["close10"]["u"], prior["data"][key]["tenth"], 1.e-9)
        for tag in ("nominal", "real"):
            require(list(g[tag]) == PLAN["endpoints"], "Endpoint set")
            for group in g[tag].values():
                proof = group["proof"]
                for idx, name in enumerate(PLAN["quotes"]):
                    entry = group[name]
                    u, r = entry["u"], entry["basis_sd_over_return_sd"]
                    rho = entry["correlation"]
                    close((r - rho) / math.sqrt(1 + r*r - 2*r*rho), u)
                    j = -idx
                    num, gap = proof["orientation"][j], proof["separation"][j]
                    close(gap, num*num*(1 - (g["limit"] / u)**2), 1.e-10)
                ok = min(*proof["orientation"], *proof["separation"]) > 1.e-10
                require(group["separated"] == ok, "Orientation and squared inequality")
    return v


def run(contracts, out):
    private_directory(out)
    items = rows(contracts / "contracts.csv", read(ct.OUT)["local_sha256"]["contracts.csv"])
    require(len(items) == 20, "Contracts")
    v = dict(sha256_lf=fingerprints(FILES), plan=PLAN, windows={})
    saved = []
    for key, (a, b) in PLAN["slice"].items():
        tab = items[a:b]
        def price(k):
            return np.log([float(q[k]) for q in tab])
        window = v["windows"][key] = dict(limit=ce.bound(b-a, False))
        p = price("spot10")
        quotes = [price(k)-p for k in PLAN["quotes"]]
        for tag in ("nominal", "real"):
            data = window[tag] = {}
            cpi = price("before_cpi") - price("end_cpi") if tag == "real" else 0.
            for k in PLAN["endpoints"]:
                r = price(k) - p + cpi
                proof = prove(*quotes, r, window["limit"])
                ok = min(*proof["orientation"], *proof["separation"]) > 1.e-10
                group = data[k] = dict(proof=proof, separated=ok)
                for q, z in zip(PLAN["quotes"], quotes, strict=True):
                    u = float(ce.measure(z, r))
                    rho = float(np.corrcoef(z, r)[0, 1])
                    ratio = float(z.std()/r.std())
                    limit = window["limit"]
                    lower = max(0., abs(u) * math.sqrt(1-limit**2) - limit*math.sqrt(1-u**2))
                    group[q] = dict(u=u, correlation=rho, basis_sd_over_return_sd=ratio,
                                    omitted_over_error=lower)
                    saved.append(dict(key=key, measure=tag, terminal=k, quote=q, **group[q]))
    return finish(out, validate(v), {"proxy.csv": saved})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("contracts", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--publish", action="store_true")
    opt = parser.parse_args()
    v = run(opt.contracts, opt.out)
    if opt.publish:
        write_json(OUT, v)
