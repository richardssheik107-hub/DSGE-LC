"""#497. Isolate the terminal-horizon sensitivity of matched delivery trees."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from . import delivery_market as market
from .record import ROOT, digest, finish, fingerprints, private_directory, read, require, write_json

rep, b = market.rep, market.b
DOC = ROOT / "references/lc_evidence_delivery_horizon_20261226.json"
REGISTRATION = read(DOC)
FILES = list(dict.fromkeys([
    *market.FILES, *(s.OUT for s in rep.SOURCES.values()), market.OUT, DOC, Path(__file__).resolve(),
]))
DEPTHS = (4, 5)
WINDOWS = {"book": ("all", "common_lag", "delayed"), "tail": ("extension",)}
FIELDS = ("spot", "forward", "q", "physical", "inv", "planned")
EPS = market.EPS


def branch_arrays(rows, layer):
    """Use parent and innovation indices, never sorted outcomes or fitted weights."""
    require(layer in (0, 1), "Registered parent layer")
    n = 8**layer
    support = [(int(r["parent"]), int(r["branch"])) for r in rows]
    require(support == list(product(range(n), range(8))), "Complete ordered branch support")
    parent, child = {}, {}
    for stage, array in (("p", parent), ("c", child)):
        for key in FIELDS:
            x = np.array([float(r[f"{stage}_{key}"]) for r in rows]).reshape(n, 8)
            require(np.isfinite(x).all(), "Finite branch outcomes")
            if key == "inv":
                require((x >= -b.K["raw"]).all(), "Flexible stock floor")
            else:
                require((x > 0).all(), "Positive branch outcomes")
            if stage == "p":
                require((x == x[:, :1]).all(), "One outcome per compressed parent")
                x = x[:, :1]
            array[key] = x
        array["basis"] = np.log(array["forward"] / array["spot"])
    return parent, child


def coordinates(rows, layer, survival):
    require(0 < survival <= 1, "Inventory survival")
    parent, child = branch_arrays(rows, layer)
    net = child["physical"] - survival * parent["physical"]
    delivered = np.array([float(r["c_physical_delivery"]) for r in rows]).reshape(net.shape)
    rep.close(net, child["q"] - delivered, 1e-8)
    levels = {f"{side}_{k}": v for side, x in (("parent", parent), ("child", child))
              for k, v in x.items()}
    levels["net_stock"] = net
    levels["net_stock_over_parent_q"] = net / parent["q"]
    directions = {f"change_{k}": child[k] - parent[k] for k in parent}
    directions.update(parent_basis=parent["basis"], child_basis=child["basis"], net_stock=net)
    limit = {side: x["inv"] <= b.K["raw"] for side, x in (("parent", parent), ("child", child))}
    support = {
        "spot": np.log(child["spot"] / parent["spot"]),
        "primary": np.log(child["q"] / parent["q"]),
        "steel": np.log(child["q"] / parent["q"]),
        "stock": np.log(child["physical"] / parent["physical"]),
        "basis": child["basis"],
        "steel_vs_plan": np.log(child["q"] / parent["planned"]),
        "net_stock": levels["net_stock_over_parent_q"],
    }
    return levels, directions, limit, support


def realized(obs, survival):
    actual = {k: obs[k] for k in ("spot", "primary", "steel", "stock", "basis") if k in obs}
    actual["steel_vs_plan"] = obs["steel"] - obs["g"]
    actual["net_stock"] = obs["cover"] * np.exp(obs["steel"]) * (
        -np.expm1(np.log(survival) - obs["stock"])
    )
    require(np.isfinite(list(actual.values())).all() and obs["cover"] > 0, "Finite observed support")
    return actual


def signals(x):
    return (x > EPS).astype(int) - (x < -EPS).astype(int)


def paired_month(left, right, obs, survival):
    root4, rows4 = left
    root5, rows5 = right
    for key in ("date", "shift", "layer", "balance"):
        require(root4[key] == root5[key], "Same registered date and inherited order design")
    for key in ("opening", "initial_order"):
        require(float(root4[key]) == float(root5[key]), "Same opening stock and inherited order")
    layer = int(root4["layer"])
    levels4, dir4, limits4, support4 = coordinates(rows4, layer, survival)
    levels5, dir5, limits5, support5 = coordinates(rows5, layer, survival)
    result = {}
    for key, value in levels4.items():
        delta = levels5[key] - value
        result["delta", key] = dict(mean=float(delta.mean()), mean_abs=float(abs(delta).mean()),
                                    max_abs=float(abs(delta).max()))
    for key, value in dir4.items():
        old, new = signals(value), signals(dir5[key])
        result["direction", key] = dict(
            opposite=float((old * new < 0).mean()),
            to_neutral=float(((old != 0) & (new == 0)).mean()),
            from_neutral=float(((old == 0) & (new != 0)).mean()),
        )
    for key, old in limits4.items():
        new = limits5[key]
        result["stock_floor", key] = dict(
            d4=float(old.mean()), d5=float(new.mean()),
            enters=float((~old & new).mean()), exits=float((old & ~new).mean()),
        )
    for key, value in realized(obs, survival).items():
        def gap(x):
            return max(0.0, float(x.min() - value), float(value - x.max()))

        g4, g5 = gap(support4[key]), gap(support5[key])
        outside4, outside5 = g4 > EPS, g5 > EPS
        result["marginal_support", key] = dict(
            d4_outside=int(outside4), d5_outside=int(outside5),
            returns=int(outside4 and not outside5), leaves=int(not outside4 and outside5),
            d4_gap=g4, d5_gap=g5,
        )
    return result


def window(expected, left, right, calculations):
    paired = [d for d in expected if d in left and d in right]
    require(set(paired) <= set(calculations), "Paired outcomes")
    report = dict(
        expected=len(expected),
        paired=len(paired),
        full_window=len(paired) == len(expected),
        missing_d4=[d for d in expected if d not in left],
        missing_d5=[d for d in expected if d not in right],
        metrics={},
    )
    if not paired:
        return report
    dates = [calculations[d] for d in paired]
    require(all(set(r) == set(dates[0]) for r in dates), "Common observed variables within window")
    for (family, variable), measures in dates[0].items():
        combined = {}
        for measure in measures:
            values = [r[family, variable][measure] for r in dates]
            if family == "marginal_support" and measure in {"d4_outside", "d5_outside", "returns", "leaves"}:
                combined[measure] = sum(values)
            elif measure == "max_abs":
                combined[measure] = max(values)
            else:
                combined[measure] = float(np.mean(values))
        report["metrics"].setdefault(family, {})[variable] = combined
    return report


def sources(base, scope):
    suffix = "" if scope == "book" else "后段"
    return (base / f"交付树{suffix}A", base / f"交付复核{suffix}A", base / f"交付复核{suffix}B")


def accepted_roots(calendar, branch_rows, index, vintage, shift):
    branches = defaultdict(list)
    for row in branch_rows:
        if int(row["shift"]) == shift:
            branches[row["date"]].append(row)
    dates = [r for r in calendar if int(r["shift"]) == shift]
    require(len(dates) == len(vintage) and {r["date"] for r in dates} == set(vintage),
            "Complete registered date ledger at this depth")
    accepted = {}
    for r in dates:
        date = r["date"]
        old = index["calendar"][date]
        registered = vintage[date]
        require(old["target"] == registered and r["balance"] == registered["month"]
                and int(r["layer"]) == registered["layer"], "Same vintage and parent layer")
        expected = old["keep"].get(str(shift))
        has_root = r["status"] == "accepted"
        require(has_root == bool(expected) == (date in branches), "Exact audited target selection")
        if has_root:
            require(r["trial"] == expected and float(r["opening"]) == registered["opening"],
                    "Exact audited root and opening balance")
            accepted[date] = r, branches[date]
    return accepted


def check_market_root(roots, receipt, shift, count):
    label = f"{receipt['name']}_{shift}"
    observed = roots[label]
    require(observed["index"] == receipt["index"]
            and observed["branches"] == receipt["local_sha256"]["branches.csv"]
            and observed["n"] == count, "Same accepted dated branches as #484")


def load_design(base, scope, ix, mode, version, vintage, certificate, market_roots):
    archive, a, b_replica = sources(base, scope)
    primary, other = (a, b_replica) if version == "A" else (b_replica, a)
    depth_tables, policy = {}, {}
    for depth in DEPTHS:
        key = (ix, mode, depth)
        name = rep.tag(*key)
        first, tables = rep.record(primary, archive, *key)
        second, other_tables = rep.record(other, archive, *key)
        receipt = {k: v for k, v in first.items() if k != "sha256_lf"}
        require(first == second and tables == other_tables and receipt in certificate["cases"],
                "Identical verified A/B date and branch receipts")
        rule = rep.replicas(a, b_replica, key)
        require(rule == certificate["rules"][name], "Certified positioning and timing rule")
        index = read(b.group(archive, *key) / "index.json")
        require(set(index["calendar"]) == set(vintage) and index["origin"] == rule["origin"]
                and index["policy"] == rule["timing_source"], "Indexed rule and calendar")
        policy[depth] = {k: field for k, field in rule.items() if k != "receipts"}
        depth_tables[depth] = {
            shift: accepted_roots(tables[1], tables[2], index, vintage, shift)
            for shift in b.P["offsets"]
        }
        for shift, outcomes in depth_tables[depth].items():
            check_market_root(market_roots, receipt, shift, len(outcomes))
    require(policy[4] == policy[5], "Same seed, timing, shock and positioning rule at both depths")
    return depth_tables


def preflight(base):
    for scope, source in rep.SOURCES.items():
        archive, a, b_replica = sources(base, scope)
        for key in rep.designs(DEPTHS):
            needed = [b.group(archive, *key) / "index.json"]
            for replica in (a, b_replica):
                needed.extend(b.group(replica, *key) / name for name in
                              ("audit.json", "replica.json", *rep.NAMES))
            require(all(p.is_file() for p in needed),
                    f"Pending complete #480/#483 archive and A/B rebuilds: {scope} {rep.tag(*key)}")
        require(source.OUT.is_file(), f"Pending #480/#483 portable audit: {scope}")
    require(market.OUT.is_file(), "Pending #484 portable market audit")


def run(study, base, version, dest, paired_only=False):
    require(version in ("A", "B"), "Choose A or B")
    preflight(base)
    other = "B" if version == "A" else "A"
    market_audit = market.validate()
    obs = market.panel(study, version)
    require(obs == market.panel(study, other), "Same verified observed panel")
    scopes, rows = {}, []
    for scope, windows in WINDOWS.items():
        source = rep.SOURCES[scope]
        certificate = rep.validate(scope)
        vintage = source.vintages(study, version)
        require(vintage == source.vintages(study, other), "Same reopening vintage")
        groups = {}
        for ix, mode, _ in rep.designs([DEPTHS[0]]):
            tree = b.s.system(study, ix, mode, version)
            survival = float(tree.m.p.inventory_survival)
            depth_tables = load_design(base, scope, ix, mode, version, vintage, certificate,
                                       market_audit[scope]["roots"])
            for shift in b.P["offsets"]:
                left, right = (depth_tables[depth][shift] for depth in DEPTHS)
                group = f"i{ix}_{mode}_{shift}"
                calculations = {
                    date: paired_month(left[date], right[date], obs[date], survival)
                    for date in source.DATES if date in left and date in right
                }
                report = {name: window(market.WINDOWS[name], left, right, calculations) for name in windows}
                require(paired_only or all(w["full_window"] for w in report.values()),
                        f"Incomplete paired dates in {scope} {group}. Use --paired-only for restricted windows.")
                groups[group] = report
                for date, result in calculations.items():
                    for (family, variable), values in result.items():
                        for measure, value in values.items():
                            rows.append(dict(scope=scope, group=group, date=date, family=family,
                                             variable=variable, measure=measure, value=value))
        scopes[scope] = groups

    require(rows, "No dates accepted by both depths")
    report = dict(id=REGISTRATION["id"], comparison="finite_horizon_terminal_sensitivity",
                  sha256_lf=fingerprints(FILES), scopes=scopes)
    dest = private_directory(dest)
    report = finish(dest, report, {"monthly.csv": rows})
    write_json(dest / "replica.json", dict(version=version, audit=digest(dest / "audit.json")))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--version", choices=("A", "B"), required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--paired-only", action="store_true", help="Allow explicitly incomplete common windows")
    args = parser.parse_args()
    try:
        run(**vars(args))
    except ValueError as error:
        parser.exit(2, f"{error}\n")
    print("Verified paired horizon comparison written to the private destination.")
