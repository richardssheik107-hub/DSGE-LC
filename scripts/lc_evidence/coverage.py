"""Render a public, offline map of eligible paths and the first failed continuations."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

from .record import (
    HERE,
    audit,
    check_hashes,
    digest,
    fingerprints,
    finish,
    private_directory,
    read,
    require,
    rows,
)

TEMPLATE = HERE / "coverage.html"
OUTPUT = "随机政策适用范围.html"
TABLE = audit("boundary").with_suffix(".csv")
KEYS = ["boundary", "horizon", "domains"]
FILES = [Path(__file__).resolve(), TEMPLATE, TABLE, *(audit(k) for k in KEYS)]
COUNTS = (
    "n",
    "failed",
    "prior_pass",
    "prior_failed",
    "first_hits",
    "still_failed",
    "passes_after_failure",
    "ever_failed",
)


def counts(v):
    c = {k: int(v[k]) for k in COUNTS}
    require(
        all(0 <= n <= 16 for n in c.values())
        and c["n"] == 16
        and c["prior_failed"] in [0, 16]
        and c["prior_pass"] + c["prior_failed"] == 16
        and c["first_hits"] + c["still_failed"] == c["failed"]
        and c["still_failed"] + c["passes_after_failure"] == c["prior_failed"]
        and c["ever_failed"] == c["prior_failed"] + c["first_hits"],
        "Inconsistent history flags",
    )
    return c


def check_detail(records, table):
    b = records["boundary"]
    a = records["horizon"]
    parent = records["domains"]["parts"]["corners"]
    require(
        a["policy"] == b["policy"] == parent["policy"]
        and a["plan"]["months"] == b["plan"]["months"]
        and b["parent_history"] == parent["local_sha256"]["history.csv"]
        and a["plan"]["tolerance"] == b["plan"]["tolerance"] == 1e-8
        and b["original"]["failed"] == parent["failures"]
        and not a["global"]
        and not b["global"],
        "Evidence domains",
    )
    lengths = b["plan"]["lengths"]
    groups = b["histories"]
    require(
        [h["j"] for h in groups] == list(range(16))
        and len(table) == 16 * len(lengths)
        and [r["k"] for r in b["by_length"]] == lengths,
        "Design",
    )
    items = []
    for group in b["by_length"]:
        k = group["k"]
        block = [v for v in table if int(v["k"]) == k]
        require([int(v["j"]) for v in block] == list(range(16)), "Missing combination")
        for j, v in enumerate(block):
            d = counts(v)
            first = groups[j]["first_h"]
            require(
                (first is not None and first < k) == bool(d["prior_failed"]) and not int(v["domain"]),
                "Do not label a prior failure as a new one",
            )
            items.append({**d, "j": j, "k": k, "max_raw": float(v["max_raw"]), "worst": v["worst"]})
        require(all(sum(int(v[key]) for v in block) == group[key] for key in COUNTS), "Group accounting")
    require(
        len(items) == len({(v["j"], v["k"]) for v in items})
        and sum(v["failed"] for v in items) == b["continuations"]["failed"],
        "Release totals",
    )
    return items


def dataset():
    reports = {k: read(audit(k)) for k in KEYS}
    for rec in reports.values():
        for name, sha in rec["sha256_lf"].items():
            require(digest(HERE.parents[1] / name, True) == sha, "Upstream inputs")
    b = reports["boundary"]
    h = reports["horizon"]
    require(digest(TABLE, True) == b["local_sha256"]["prefix_detail.csv"], "Input CSV")
    cases = check_detail(reports, rows(TABLE))
    return {
        "policy": b["policy"],
        "lengths": b["plan"]["lengths"],
        "histories": b["histories"],
        "summary": b["by_length"],
        "cases": cases,
        "excess": b["excess"],
        "input": base64.b64encode(TABLE.read_bytes().replace(b"\r\n", b"\n")).decode("ascii"),
        "original": b["original"],
        "precision": b["euler"],
        "switch": b["continuations"],
        "iid": {
            n: h[n]
            for n in (
                "observed_paths",
                "visited",
                "failed_paths",
                "upper_failure_probability",
                "max_raw",
                "prefixes",
            )
        },
        "first": sum(v["first_hits"] for v in cases),
        "continuing": sum(v["still_failed"] for v in cases),
        "recovered": sum(v["passes_after_failure"] for v in cases),
    }


def build(out=None):
    data = dataset()
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    template = TEMPLATE.read_text(encoding="utf8")
    require(template.count("@@DATA@@") == 1, "Template")
    html = template.replace("@@DATA@@", text).encode("utf8")
    info = {
        "sha256_lf": fingerprints(FILES),
        "policy": data["policy"],
        "cells": len(data["cases"]),
        "branches": data["switch"]["n"],
        "first": data["first"],
        "continuing": data["continuing"],
        "passing_after_failure": data["recovered"],
        "html_sha256": hashlib.sha256(html).hexdigest(),
        "scope": "Counts on prespecified conditional branches only. New hits are separated from failed prefixes. No empirical risk, parameter, or global existence inference.",
    }
    if out is None:
        r = read(audit("coverage"))
        check_hashes(r, FILES)
        require(r == {**info, "local_sha256": r["local_sha256"]}, "Mismatch")
        return r
    folder = private_directory(out)
    with (folder / OUTPUT).open("xb") as f:
        f.write(html)
    return finish(folder, info, {"按时点汇总.csv": data["summary"]})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    print(build(args.out)["html_sha256"])
