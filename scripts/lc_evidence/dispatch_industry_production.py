"""#839. Read frozen D production on the original #816/#817 addresses only."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import dispatch_utilization_cells as cells, dispatch_v2_checks as near
from .record import ROOT, digest, months, read, require

ref = near.ref
FILES = list(dict.fromkeys([*near.FILES, *near.PUBLIC, *cells.FILES,
                            Path(__file__).resolve(),
                            ROOT / "tests/test_lc_dispatch_industry_production.py"]))
DAYS, ROUTES, N = near.DAYS, cells.ROUTES, near.N
FIELDS = ("q", "load", "active", "installed")
EPS = ref.ROUND
same = cells.same


def _calendar():
    require(DAYS == tuple(d for d in months("2024-08", "2026-06") if d != "2025-04")
            and ROUTES == ("sc", "mica", "salt") and EPS == 1.e-10
            and ref.PAIRS == tuple((d, k) for d in DAYS for k in range(8))
            and N == {d: 512 if d == "2026-03" else 64 for d in DAYS},
            "Frozen production order and delayed March layer")


def _ratios(q, a, K, usable, shares, space):
    """Signed unused slots stay signed even on a face within tolerance."""
    n = len(q)
    require(q.shape == a.shape == (n, 3) and K.shape == (n, 1) and shares.shape == (3,)
            and space.shape == (n, 6) and n > 0 and 0 < usable <= 1.
            and all(np.isfinite(v).all() for v in (q, a, K, shares, space))
            and (shares > 0).all() and (q > 0).all() and ((a > 0) & (a < K)).all()
            and space.min() >= -ref.T, "Three positive route levels and six feasible slots")
    same(shares.sum(), 1., "Exhaustive production shares")
    available = usable * shares * a
    same(q + space[:, :3] + space[:, 3:], available, "Total available active slots")
    load = q / available
    active = a / K
    installed = load * active
    same(installed, q / (usable * shares * K), "Load times activity on installed capital")
    return dict(q=q, load=load, active=active, installed=installed)


def _level(t, x, v):
    m = t.m
    z = t.allocation(x, v)
    q = cells.native._routes(z, len(x))
    a = cells._lines(z, "a")
    K = cells._capacity(m.p, x)
    same(K[:, 0], z["capacity"], "Ramped capital")
    same(a, (m.positive_anchor * np.exp(v[:, :24]))[:, 19:22], "Current activity controls")
    same(m.other + m.ded * m.mix, m.shares, "Own and dedicated route shares")
    # The #711 field q alone excludes tolling. Check the inclusive quantities
    # against the independent own-slot dispatch and the actual toll allocation.
    raw = cells.native.supply.measure(t, x, z)
    same(raw["own"], z["raw_rate"] * a * m.other, "Own production from occupied slots")
    same(raw["own"] + raw["toll"], q, "Production includes tolling exactly once")
    same(z["toll"][:, None] * m.mix, cells._lines(z, "toll"), "Allocated toll quantities")
    return _ratios(q, a, K, m.usable, m.shares, z["space"]), z


def _pair(t, X, V, j):
    """Installed BOTH. Parent-major, then eight native representatives."""
    require(j in (1, 2) and len(X) == len(V) == 5 and t.mode == "near" and t.ix == 1
            and not t.extra and t.m.pickup_r == .09375 and t.m.flex_k == t.m.u
            and t.m.title_excluded == 0., "Original four-period BOTH policy")
    before, z = _level(t, X[j-1], V[j-1])
    after, _ = _level(t, X[j], V[j])
    require(len(before["q"]) == 8**(j-1) and len(after["q"]) == 8**j, "Branch count")
    # Recheck every state column and native child position, not just aggregate Q.
    gaps = ref.state._edge(t, X[j-1], z, X[j])
    require(all(0 <= g <= EPS for g in gaps.values()), "Inherited state and shock order")
    same(X[j][:, 4], np.repeat(z["q"], 8), "Actual prior production")
    same(X[j][:, 20:23], np.repeat(cells._lines(z, "a"), 8, axis=0), "Inherited activity")
    return {name: np.stack((np.repeat(before[name], 8, axis=0), after[name]), axis=1)
            for name in FIELDS}


def _check_day(z, n, gross=None):
    require(tuple(z) == FIELDS and n in (64, 512), "D route fields and date size")
    for v in z.values():
        require(v.shape == (n, 2, 3) and v.dtype == np.float64
                and np.isfinite(v).all() and (v > 0).all(), "Finite positive pair matrix")
        require(np.array_equal(v[:, 0], np.repeat(v[::8, 0], 8, axis=0)),
                "One parent per native group of eight")
    require((z["active"] < 1.).all(), "Strictly interior activity")
    same(z["installed"], z["load"] * z["active"], "Both dates of each product")
    if gross is not None:
        require(gross.shape == (n//8, 8) and gross.dtype == np.float64
                and np.isfinite(gross).all() and (gross > 0).all(), "#817 output multiples")
        total = z["q"].sum(axis=2)
        same((total[:, 1] / total[:, 0]).reshape(-1, 8), gross,
             "#817 same-address gross output, not the average of route growth")


def _source(lab, edition):
    """Bind #607 controls to #816 signs and #817's model-only quantity keys."""
    _calendar()
    require(edition in ("A", "B"), "Original archive A or B")
    releases = list(map(read, near.PUBLIC))
    near.verify(releases)
    receipt = read(ref.PUBLIC)
    book = ref.book(lab, edition)
    require(ref.canonical([book[k] for k in ref.PAIRS]) == receipt["reference"],
            "Signed #816 root inventory")
    folder = ref.private(lab) / "observation"
    file = folder / f"addresses{edition}.npz"
    require(read(folder / f"archive{edition}.json") == releases
            and digest(file) == releases[0]["addresses"], "Signed #817 edition")
    return book, file, dict(reference=receipt["reference"], addresses=releases[0]["addresses"])


def _panel_hash(panel):
    require(tuple(panel) == DAYS, "Chronological target dates")
    h = sha256()
    for d in DAYS:
        _check_day(panel[d], N[d])
        h.update(d.encode("ascii"))
        for field in FIELDS:
            h.update(field.encode("ascii"))
            h.update(panel[d][field].astype("<f8", copy=False).tobytes(order="C"))
    return h.hexdigest()


def extract(lab, edition):
    """Read one archive. Return days of (addresses,parent/child,routes) and an aggregate proof."""
    lab = Path(lab).resolve()
    study = lab.parent.parent
    book, file, proof = _source(lab, edition)
    stream = ref.signed.stream(study / "交付与存量_20261226", study / "交付与货权_20261227",
                               edition, 0, 1)
    parts = {}
    for day, k, j, t, (X, V), seal, _, key in stream:
        require((day, k) not in parts and j == (2 if day == "2026-03" else 1)
                and book[day, k]["inputs"]["seal"] == ref.canonical(seal)
                and [r["sign"] for r in book[day, k]["checks"]] == [2*k+1, 2*k]
                and key["sign"] == 2*k+1, "Original signed address and controls")
        saved = t.s
        try:
            t.s = X[0][0].copy()
            with ref.control.model.installed(t, "both"), np.errstate(all="raise", under="ignore"):
                parts[day, k] = _pair(t, X, V, j)
        finally:
            t.s = saved
    require(tuple(parts) == ref.PAIRS, "Each original pair once and in order")
    panel = {}
    with np.load(file, allow_pickle=False) as archive:
        for day in DAYS:
            panel[day] = {field: np.concatenate([parts[day, k][field] for k in range(8)])
                          for field in FIELDS}
            _check_day(panel[day], N[day], archive[day+"_q"])
    require(digest(file) == proof["addresses"], "Stable address archive")
    proof.update(days=len(DAYS), roots=len(parts), parents=sum(N.values())//8,
                 addresses_count=sum(N.values()), routes=len(ROUTES), panel_sha256=_panel_hash(panel))
    return panel, proof


def verify_pair(A, B):
    """Compare independently extracted editions without merging their observations."""
    a, left = A
    b, right = B
    require(left == right and left["panel_sha256"] == _panel_hash(a) == _panel_hash(b)
            and all(np.array_equal(a[d][f], b[d][f]) for d in DAYS for f in FIELDS),
            "Exact A/B route levels and proofs")
    return A


def load(lab):
    """Read both archive lineages independently, retaining only one sample."""
    return verify_pair(extract(lab, "A"), extract(lab, "B"))
