"""#844 inputs. Replay authenticated D controls without solving or scoring."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from . import dispatch_industry_production as production, dispatch_joint_trace as trace
from .record import ROOT, digest, read, require


ref = production.ref
DAYS, N, EPS = production.DAYS, production.N, production.EPS
EVENTS = ("2025-08", "2026-02")
FIELDS = ("q", "stock", "picked", "flex", "spot", "forward")
COLS = dict(q="q", stock="plant_stock", picked="picked", flex="ds", spot="spot", forward="forward")
FILES = list(dict.fromkeys([
    *production.FILES, Path(production.__file__).resolve(), *trace.FILES, trace.PUBLIC,
    Path(__file__).resolve(), ROOT / "tests/test_lc_dispatch_industry_episode.py",
]))


def _level(t, x, v):
    """Check the producer's physical stock separately from free and paid lots."""
    z = t.allocation(x, v)
    g = {field: z[name] for field, name in COLS.items()}
    require(all(a.shape == (len(x),) and a.dtype == np.float64 and np.isfinite(a).all()
                for a in g.values())
            and all((g[k] > 0).all() for k in FIELDS if k != "flex")
            and (g["flex"] >= 0).all(), "Finite physical and price levels")
    same = production.same
    m = t.m
    same(g["stock"], z["inv"] + m.e * z["due_next"] / m.loss + z["held"],
         "Plant stock includes prepared lots and all paid stock held at the plant")
    same(z["earmarked"] + z["client"], m.e * z["due_next"] / m.loss, "Prepared lot quantity")
    same(g["picked"], z["due"] - z["held"] + m.loss * z["held_old"], "Physical contract pickup")
    same(z["gate_out"], g["picked"] + g["flex"], "Plant gate quantities counted once")
    return g, z


def _inherit(t, before_x, before, after_x, after):
    """Native transition, gross physical balance and parties' inheritance."""
    m = t.m
    old, z = before
    new, next_z = after
    errors = ref.state._edge(t, before_x, z, after_x)
    require("restart" in errors and "full_transition" in errors
            and all(0 <= v <= EPS for v in errors.values()), "All state columns and native child order")
    rep = lambda a: np.repeat(a, 8)
    same = production.same
    same(after_x[:, 4], rep(old["q"]), "Inherited actual production")
    same(after_x[:, 5], rep(z["c"]), "Inherited new order")
    same(after_x[:, 16], rep(old["forward"]), "Inherited settlement quote")
    same(after_x[:, 18], rep(z["inv"]), "Inherited free plant stock")
    same(after_x[:, 19], rep(z["due_next"]), "Inherited contract due")
    same(next_z["held_old"], rep(z["held"]), "Inherited paid stock awaiting pickup")
    same(after_x[:, 18] + m.e * after_x[:, 19] / m.loss + next_z["held_old"],
         rep(old["stock"]), "Inherited total physical stock")
    same(new["q"] - new["picked"] - new["flex"], new["stock"] - m.loss * rep(old["stock"]),
         "Original #656 gross plant balance")


def _paths(levels):
    """One row per layer-three address, with its own successive ancestors."""
    require(tuple(levels) == (0, 1, 2, 3), "Three completed dynamic steps")
    return {key: np.column_stack([np.repeat(levels[i][0][key], 8**(3-i)) for i in levels])
            for key in FIELDS}


def _recover(t, X, V, j, episode):
    require(j in (1, 2) and (not episode or j == 1)
            and len(X) == len(V) == 5 and t.mode == "near" and t.ix == 1
            and t.closure == "worker" and not t.extra
            and (t.m.loss, t.m.pickup_r, t.m.title_excluded, t.m.e) == (.99, .09375, 0., .25)
            and t.m.flex_k == t.m.u, "Original signed BOTH dynamics and clock")
    for i, (x, v) in enumerate(zip(X, V, strict=True)):
        require(x.shape == (8**i, 27) and v.shape == (8**i, 32)
                and x.dtype == v.dtype == np.float64
                and np.isfinite(x).all() and np.isfinite(v).all(), "Original native layers")
    first, last = (0, 3) if episode else (j-1, j)
    levels = {i: _level(t, X[i], V[i]) for i in range(first, last+1)}
    for i in range(first, last):
        _inherit(t, X[i], levels[i], X[i+1], levels[i+1])
    before, after = levels[j-1][0], levels[j][0]
    pair = {key: np.column_stack((np.repeat(before[key], 8), after[key])) for key in FIELDS}
    return pair, _paths(levels) if episode else None


def _check_day(data, n):
    require(tuple(data) == FIELDS, "Consistent level fields")
    for v in data.values():
        require(v.shape == (n, 2) and v.dtype == np.float64 and np.isfinite(v).all()
                and np.array_equal(v[:, 0], np.repeat(v[::8, 0], 8)), "Parent grouped with its eight children")


def _check_path(data, monthly):
    require(tuple(data) == FIELDS, "Consistent episode fields")
    for k, a in data.items():
        require(a.shape == (4096, 4) and a.dtype == np.float64 and np.isfinite(a).all(),
                "Eight roots with all 512 three-step paths each")
        for j in range(3):
            step = 8**(3-j)
            require(np.array_equal(a[:, j], np.repeat(a[::step, j], step)),
                    "One level per original ancestor prefix")
        require(np.array_equal(a[::64, :2], monthly[k]), "Episode starts with its own target transition")
    production.same(data["q"][:, 1:] - data["picked"][:, 1:] - data["flex"][:, 1:],
                    data["stock"][:, 1:] - .99 * data["stock"][:, :-1], "All three gross balances")


def _compare(monthly, native_q, archive):
    """Check the same signed target against #817 growth and #656 node measures."""
    n = len(monthly["q"])
    require(native_q.shape == (n//8, 8) and native_q.dtype == np.float64 and np.isfinite(native_q).all()
            and archive.shape == (n, 4+len(trace.FIELDS)+2*len(trace.MEASURES))
            and archive.dtype == np.float64, "Same #817 and #656 target addresses")
    previous_q = monthly["q"][:, 0]
    log_p = np.log(monthly["spot"][:, 1])
    dc = {
        "q": monthly["q"][:, 1]/previous_q,
        "picked": monthly["picked"][:, 1]/previous_q,
        "flex": monthly["flex"][:, 1]/previous_q,
        "stock": (monthly["stock"][:, 1]-monthly["stock"][:, 0])/previous_q,
        "level": monthly["stock"][:, 1]/previous_q,
        "loss": .01*monthly["stock"][:, 0]/previous_q,
        "logspot": log_p,
        "logbasis": np.log(monthly["forward"][:, 1]/monthly["spot"][:, 1]),
    }
    same = production.same
    same(dc["q"].reshape(native_q.shape), native_q, "Original #817 output multiples by address")
    for k, v in dc.items():
        same(v, archive[:, 4+len(trace.FIELDS)+trace.MEASURES.index(k)], "Signed #656 " + k)
    same(np.log(monthly["spot"][:, 1]/monthly["spot"][:, 0]), archive[:, 0], "#656 parent-relative spot")


def _trace_file(root):
    folder = root/"joint656"
    file = folder/"panel.npz"
    receipt = read(folder/"summary.json")
    report = read(trace.PUBLIC)
    trace.verify(report)
    require(receipt == dict(digest=digest(file), report=report), "Signed source #656")
    return file, receipt["digest"]


def _panel_hash(data, days):
    require(tuple(data) == days, "Chronological panel addresses")
    h = sha256()
    for day in days:
        require(tuple(data[day]) == FIELDS, "Preserve level fields and order")
        h.update(day.encode("ascii"))
        for field in FIELDS:
            h.update(field.encode("ascii"))
            h.update(data[day][field].astype("<f8", copy=False).tobytes(order="C"))
    return h.hexdigest()


def extract(lab, ed):
    """Return authenticated monthly pairs, two complete episodes, and aggregate proof."""
    require(ed in ("A", "B"), "Use the original signed archive A or B")
    lab = Path(lab).resolve()
    study = lab.parent.parent
    base, root = [study/folder for folder in ("交付与存量_20261226", "交付与货权_20261227")]
    book, observed, proof = production._source(lab, ed)
    trace_file, trace_sha = _trace_file(root)
    stream = ref.signed.stream(base, root, ed, 0, 1)
    pieces, event_pieces = {}, {}
    for day, k, j, t, (X, V), seal, _, key in stream:
        require((day, k) not in pieces and j == (2 if day == "2026-03" else 1)
                and book[day, k]["inputs"]["seal"] == ref.canonical(seal)
                and [item["sign"] for item in book[day, k]["checks"]] == [2*k+1, 2*k]
                and key["sign"] == 2*k+1, "Same #816 controlled root and both signed openings")
        previous = t.s
        try:
            t.s = X[0][0].copy()
            with ref.control.model.installed(t, "both"), np.errstate(all="raise", under="ignore"):
                pair, history = _recover(t, X, V, j, day in EVENTS)
        finally:
            t.s = previous
        pieces[day, k] = pair
        if history is not None:
            event_pieces[day, k] = history
    require(tuple(pieces) == ref.PAIRS and tuple(event_pieces) == tuple((d,k) for d in EVENTS for k in range(8)),
            "Complete original ordered origins and episode roots")
    monthly, paths = {}, {}
    with np.load(observed, allow_pickle=False) as addresses, np.load(trace_file, allow_pickle=False) as archived:
        require(tuple(archived["dates"]) == DAYS, "Signed #656 calendar")
        for i, day in enumerate(DAYS):
            monthly[day] = {k: np.concatenate([pieces[day,p][k] for p in range(8)]) for k in FIELDS}
            _check_day(monthly[day], N[day])
            _compare(monthly[day], addresses[day+"_q"], archived[f"both_i1_near_{i}"])
        for day in EVENTS:
            paths[day] = {k: np.concatenate([event_pieces[day,p][k] for p in range(8)]) for k in FIELDS}
            _check_path(paths[day], monthly[day])
    require(digest(observed) == proof["addresses"] and digest(trace_file) == trace_sha, "Stable source archives")
    publicproof = dict(proof, trace=trace_sha, days=len(DAYS), roots=len(pieces), root_signs=2*len(pieces),
                       addresses_count=sum(N.values()), episode_roots=len(event_pieces),
                       episode_addresses={d: len(paths[d]["q"]) for d in EVENTS},
                       monthly_sha256=_panel_hash(monthly, DAYS), paths_sha256=_panel_hash(paths, EVENTS))
    return monthly, paths, publicproof
