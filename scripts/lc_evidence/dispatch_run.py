"""Combine the retrospective timing, cost-source and procurement checks on private inputs."""

import argparse
from pathlib import Path

from . import dispatch, dispatch_bridge, dispatch_firms, dispatch_proxy, dispatch_calendar
from .record import HERE, VERIFY, audit, doc, finish, fingerprints, private_directory, require

RECEIPT = VERIFY / "lc_evidence_dispatch_20261217.json"
FILES = [Path(x.__file__) for x in (dispatch, dispatch_bridge, dispatch_firms, dispatch_proxy)]
FILES += [Path(dispatch_calendar.__file__), dispatch_calendar.PLAN]
FILES += [HERE/"dispatch_run.py", dispatch.PLAN, dispatch.PHASE1, dispatch.SUPP, doc("measurement"), audit("cost")]


def build(home):
    primary, tables = dispatch.build(home)
    result = dict(parent=dispatch.S["parent"], sha256_lf=fingerprints(FILES), primary=primary)
    for key, (summary, detail) in [
            ("exploration", dispatch_bridge.build(tables["calendar.csv"])),
            ("proxy", dispatch_proxy.build(home)),
            ("firms", dispatch_firms.build(home))]:
        require(not tables.keys() & detail.keys(), "Duplicate file name")
        result[key] = summary
        tables.update(detail)
    extra, extended = dispatch_calendar.build(tables["calendar.csv"], tables["成本代理覆盖.csv"])
    require(not tables.keys() & extended.keys(), "Duplicate table")
    tables.update(extended)
    result["calendar_check"] = extra
    result["row_counts"] = {k: len(t) for k, t in tables.items()}
    return result, tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    summary, tables = build(args.home)
    finish(private_directory(args.out), summary, tables)
    print(len(tables), sum(summary["row_counts"].values()), summary["primary"]["candidate"])


if __name__ == "__main__":
    main()
