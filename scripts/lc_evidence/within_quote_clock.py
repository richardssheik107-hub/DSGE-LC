"""Supplementary check with both current and lagged dates inside one historical methodology year."""
import argparse
from pathlib import Path

import numpy as np

from . import within_quote as w
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, rows, write_json)

METHOD = VERIFY/"lc_evidence_within_quote_method_20261223.json"
OUT = VERIFY/"lc_evidence_within_quote_clock_20261223.json"
FILES = [*w.FILES, w.OUT, METHOD, Path(w.__file__).with_name("within_quote_verify.py").resolve(),
         Path(__file__).resolve()]
QUOTES = ["before_price", "after_price", "10:15", "close", "settlement_in_range"]


def validate(record):
    w.validate(read(w.OUT))
    check_hashes(record, FILES)
    require(record["source"] == read(METHOD)["current"]["sha256"], "Reference")
    require(record["dates"] == ["2024-09", "2025-07"] and
            list(record["quotes"]) == QUOTES, "Common retrospective window")
    main = record["quotes"]["close"]["test"]["spans"]
    for row in record["quotes"].values():
        require(row["test"]["n"] == 11 and row["cuts"]["cases"] == 12, "Coverage")
        for k in w.m.MAIN:
            w.validate_entry(row["test"]["spans"][k])
            h = row["contrast"][k]
            close(h["combined"], h["other"]+h["difference"], 1.e-11)
            close(h["combined"], main[k]["components"]["reprice"]["f"], 1.e-11)
    return record


def run(archive, source, out):
    from bs4 import BeautifulSoup
    private_directory(out)
    current = read(METHOD)["current"]
    f = source/current["file"]
    require(digest(f) == current["sha256"] and f.stat().st_size == current["bytes"], "Current text")
    page = "".join(BeautifulSoup(f.read_text(encoding="utf8"), "html.parser").get_text().split())
    row = page.split("电池级碳酸锂SMM-Li-LC-001")[1].split("工业级碳酸锂SMM-Li-LC-002")[0]
    require(current["edition"] in page and all(x in row for x in
            ["工作日，北京时间上午10:00-10:10", "地区中国", "最少30实物吨", "30天内", "到厂价格",
             "30天账期或6个月承兑汇票"]), "Domestic quote")
    data = rows(archive/"sessions.csv", read(w.OUT)["local_sha256"]["sessions.csv"])
    window = [v for v in data if "2024-08-01" <= v["day"] <= "2025-07-30"]
    require(len(window) == 120 and [int(v["session"]) for v in window] == list(range(1, 11))*12,
            "Full observed windows only")
    require(all(v["before"] < "10:00:00" and v["after"] >= "10:11:00" for v in window),
            "Bracket ordering")
    p = np.array([float(v["log_spot"]) for v in window]).reshape(12, 10)
    prices = {k: np.log([float(v[k]) for v in window[10:]]).reshape(11, 10) for k in QUOTES}
    path = (p[1:], p[:-1], prices["close"])
    estimates = {}
    for k, z in prices.items():
        sample = (p[1:], p[:-1], z)
        contrast = {w.m.title(i, j): w.m.factor(path, z, i, j) for i, j in [(0, 9), (2, 5)]}
        estimates[k] = dict(test=w.m.summary(sample), cuts=w.m.drop(sample, 1), contrast=contrast)
    r = dict(source=digest(f), sha256_lf=fingerprints(FILES),
             dates=[window[10]["month"], window[-1]["month"]], quotes=estimates)
    return finish(out, validate(r), {})


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    for key in ("archive", "source", "out"):
        cmd.add_argument("--"+key, type=Path)
    cmd.add_argument("--publish", action="store_true")
    args = cmd.parse_args()
    paths = [args.archive, args.source, args.out]
    if any(paths) or args.publish:
        require(all(paths), "Missing paths")
        record = run(*paths)
        if args.publish:
            write_json(OUT, record)
        print("Domestic clock and historical calendar checked")
    else:
        validate(read(OUT))
        print("Checked public clock record only")
