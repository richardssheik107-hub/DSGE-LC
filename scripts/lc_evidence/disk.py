"""Use the validated equation checker and archived, frozen S7 solver without editing either."""

import sys

from .record import ROOT, digest, doc, read, require

LEGACY = ROOT / "scripts/lc_phase1"
if str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))
import check_settled as frozen

from model.dsge.state import effective_capacity

PROVENANCE = [
    doc("settled"),
    LEGACY / "check_settled.py",
    LEGACY / "solve_settled.py",
    LEGACY / "settled_policy.py",
    LEGACY / "taylor_algebra.py",
]


def load_policy(folder):
    m, build = frozen.load_frozen(folder)
    prior = read(doc("settled"))
    require(
        build["policy_sha256"] == prior["validation"]["policy_sha256"]
        and build["sha256_lf"] == prior["build"]["sha256_lf"],
        "Use the frozen S7 policy, not an alternative",
    )
    require(digest(folder / "policy.npz") == build["policy_sha256"], "Damaged policy")
    return m, build


def margins(s, c, raw, p):
    d = raw["diagnostics"]
    return {
        "inventory_gap": d["inventory_gap"],
        "capacity": effective_capacity(s, p) - c.q,
        "collateral": d["collateral_slack"],
        "wealth": d["financial_net_worth"],
        "next_wealth": d["min_successor_F_net_worth"],
        "debt": min(c.next_bonds[:3] - p.debt_floors),
        "consumption": min(c.consumption),
        "J": c.investment,
    }
