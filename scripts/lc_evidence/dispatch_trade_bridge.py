"""Offline rounding audit for the December 27 trade supplement, in tonnes."""

import argparse
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
from pathlib import Path

from scripts.lc_evidence import supplement_20261227 as s


PERIODS = tuple(s.months(2025, 23))
FLOWS = ("import", "export")
METRICS = (*FLOWS, "net")
SERIES = ("trade", "trade_check")
OUTPUT = s.ROOT / "local/dispatch_20261227/trade_bridge/audit.json"
FILES = (Path(__file__).resolve(), Path(s.__file__).resolve(), s.INDEX, s.RECEIPT)


@dataclass(frozen=True)
class Band:
    lower: Decimal
    upper: Decimal

    def __add__(self, other):
        return Band(self.lower + other.lower, self.upper + other.upper)

    def __sub__(self, other):
        return Band(self.lower - other.upper, self.upper - other.lower)

    def intersect(self, other):
        lo, hi = max(self.lower, other.lower), min(self.upper, other.upper)
        return Band(lo, hi) if lo <= hi else None

    def contains(self, value):
        return self.lower <= value <= self.upper

    def sign(self):
        return int(self.lower > 0) - int(self.upper < 0)


@dataclass(frozen=True)
class Printed:
    point: Decimal
    half: Decimal

    @property
    def band(self):
        return Band(max(Decimal(0), self.point - self.half), self.point + self.half)


@dataclass(frozen=True)
class Month:
    main: dict[str, Printed]
    check: dict[str, Printed]

    @property
    def conflicts(self):
        return tuple(f for f in FLOWS if self.main[f].band.intersect(self.check[f].band) is None)

    @property
    def consensus(self):
        imp, exp = (self.main[f].band.intersect(self.check[f].band) for f in FLOWS)
        return imp - exp if imp is not None and exp is not None else None


def _load(archive):
    archive = Path(archive).resolve(strict=True)
    receipt = s.verify()
    meta = {(r["series"], r["period"], r["field"]): r for r in s.read(s.INDEX)
            if r["series"] in SERIES}
    tables = {series: {} for series in SERIES}
    for series, table in tables.items():
        for name in s.INPUTS[series]:
            path = (archive / name).resolve(strict=True)
            s.require(path.is_relative_to(archive) and s.sha(path) ==
                      receipt["input_sha256_lf"][name], "trade input fingerprint: " + name)
            for row in s.read(path):
                period, field = row["date"], row["metric"]
                key = (period, field)
                marker = meta[series, period, field]
                s.require(key not in table and row.get("unit", "吨") == "吨" and
                          (row.get("source") or "Mysteel", row["published"], row["url"]) ==
                          (marker["source"], marker["published"], marker["url"]), "trade source metadata")
                value = Decimal(row.get("value") or row["mysteel_t"])
                step_text = row.get("display_step_t") or row.get("precision_t")
                step = Decimal(step_text) if step_text else Decimal(1).scaleb(value.as_tuple().exponent)
                s.require(value.is_finite() and value > 0 and step.is_finite() and step > 0,
                          "trade display precision")
                s.require(series != "trade" or step == 1, "trade primary display precision")
                table[key] = Printed(value, step / 2)
        s.require(set(table) == {(day, flow) for day in PERIODS for flow in FLOWS},
                  "trade calendar coverage")
    months = {day: Month(*({f: tables[series][day, f] for f in FLOWS} for series in SERIES))
              for day in PERIODS}
    flags = [[day, f] for day, month in months.items() for f in month.conflicts]
    s.require(flags == receipt["trade_conflicts"], "trade rounding flags")
    return months


def _net(month):
    consensus = month.consensus
    return dict(lower=float(consensus.lower) if consensus is not None else None,
                upper=float(consensus.upper) if consensus is not None else None,
                main=float(month.main["import"].point - month.main["export"].point),
                check=float(month.check["import"].point - month.check["export"].point),
                main_half=float(sum(q.half for q in month.main.values())),
                check_half=float(sum(q.half for q in month.check.values())),
                conflict=consensus is None)


def net(archive):
    """Return private YYYY-MM net points, half-steps and common flow-consistent bounds.

    Conflict rows keep both source points and half-steps with null common bounds.
    """
    return {day: _net(month) for day, month in _load(archive).items()}


def _levels(side):
    imp, exp = (side[f].band for f in FLOWS)
    return dict(zip(METRICS, (imp, exp, imp - exp)))


@dataclass(frozen=True)
class Comparison:
    main: dict[str, Band]
    check: dict[str, Band]
    affected: bool

    def overlap(self, metric):
        return self.main[metric].intersect(self.check[metric]) is not None


def _comparison(month):
    return Comparison(_levels(month.main), _levels(month.check), bool(month.conflicts))


def _change(before, after):
    return Comparison({m: after.main[m] - before.main[m] for m in METRICS},
                      {m: after.check[m] - before.check[m] for m in METRICS},
                      before.affected or after.affected)


def _counts(rows):
    return dict(total=len(rows),
                compatible={m: sum(row.overlap(m) for row in rows) for m in METRICS},
                both_flows_compatible=sum(all(row.overlap(f) for f in FLOWS) for row in rows),
                net_overlap_despite_flow_mismatch=sum(row.overlap("net") and
                    not all(row.overlap(f) for f in FLOWS) for row in rows),
                same_resolved_net_direction=sum(row.main["net"].sign() == row.check["net"].sign() != 0
                                                for row in rows),
                opposite_resolved_net_direction=sum(row.main["net"].sign() * row.check["net"].sign() == -1
                                                    for row in rows))


def _windows(rows):
    values = list(rows.values())
    return dict(all_alternatives=_counts(values), conflict_excluded=_counts([r for r in values if not r.affected]),
                affected=sum(r.affected for r in values))


def _adjacent(months):
    return {after: _change(months[before], months[after])
            for before, after in zip(PERIODS, PERIODS[1:])}


def _annual_rows(payload):
    rows = payload["data"]
    s.require(payload["count"] == len(rows) == 2 and not payload["error"], "annual Comtrade coverage")
    lookup = {"M": "import", "X": "export"}
    exact, estimated = {}, {}
    for row in rows:
        identity = (row["typeCode"], row["freqCode"], row["period"], row["reporterCode"],
                    row["partnerCode"], row["partner2Code"], row["cmdCode"],
                    row["motCode"], row["customsCode"])
        s.require(identity == ("C", "A", "2025", 156, 0, 0, "283691", 0, "C00") and
                  row["isAggregate"] is True and type(row["isNetWgtEstimated"]) is bool,
                  "annual Comtrade identity")
        flow = lookup[row["flowCode"]]
        value = Decimal(str(row["netWgt"])) / 1000
        s.require(flow not in exact and value.is_finite() and value > 0, "annual net weight")
        exact[flow] = value
        estimated[flow] = row["isNetWgtEstimated"]
    exact["net"] = exact["import"] - exact["export"]
    return exact, estimated


def _annual(archive, months):
    customs = Path(archive) / "07_customs"
    files = sorted(customs.glob("*/annual.json"))
    if not files:
        return dict(archived=False), None
    s.require(len(files) == 1, "ambiguous Comtrade annual archive")
    path, = files
    raw = path.read_bytes()
    receipt = json.loads(path.with_suffix(".check.json").read_text(encoding="utf-8-sig"))
    digest = hashlib.sha256(raw).hexdigest()
    s.require(receipt["name"] == "annual" and receipt["file"] == path.name and
              receipt["status"] == 200 and receipt["size"] == len(raw) and
              receipt["sha256"] == digest and receipt["rows"] == receipt["count"] == 2,
              "annual Comtrade response fingerprint")
    exact, estimated = _annual_rows(json.loads(raw, parse_float=Decimal))
    rows = s.read(customs / "年度数据.csv")
    summary = {row["方向"]: row for row in rows}
    s.require(len(rows) == 2 and set(summary) == {"进口", "出口"}, "annual summary coverage")
    for flow, label in zip(FLOWS, ("进口", "出口")):
        row = summary[label]
        s.require(row["统计年"] == "2025" and Decimal(row["净重千克"]) / 1000 == exact[flow] ==
                  Decimal(row["实物吨"]) and row["净重估算标记"] == str(estimated[flow]) and
                  row["汇总标记"] == "True" and row["查询"] == receipt["url"], "annual summary mismatch")
    zero = Band(Decimal(0), Decimal(0))
    current = [months[m] for m in PERIODS[:12]]
    bands = {side: {m: sum((getattr(row, side)[m] for row in current), zero) for m in METRICS}
             for side in ("main", "check")}
    public = dict(archived=True, reported_weight_estimated=estimated, complete_months=len(current),
                  conflicted_months=sum(row.affected for row in current),
                  annual_inside_rolling_rounding={side: {m: band.contains(exact[m]) for m, band in b.items()}
                                                  for side, b in bands.items()})
    private = dict(path=path.relative_to(archive).as_posix(), sha256=digest,
                   tonnes={m: str(v) for m, v in exact.items()}, rolled_bands=_bands(bands))
    return public, private


def _bands(sides):
    return {side: {m: [str(b.lower), str(b.upper)] for m, b in bands.items()}
            for side, bands in sides.items()}


def _details(rows):
    return {day: dict(affected=row.affected, bands=_bands(dict(main=row.main, check=row.check)),
                      compatible={m: row.overlap(m) for m in METRICS}) for day, row in rows.items()}


def run(archive):
    """Write private detail under local/ and return counts without observed quantities."""
    archive = Path(archive).resolve(strict=True)
    months = _load(archive)
    levels = {day: _comparison(month) for day, month in months.items()}
    changes = _adjacent(levels)
    annual, annual_private = _annual(archive, levels)
    summary = dict(months=_windows(levels), adjacent_changes=_windows(changes),
                   conflicts={f: sum(f in month.conflicts for month in months.values()) for f in FLOWS},
                   annual_2025=annual)
    report = dict(summary=summary, net={day: _net(month) for day, month in months.items()},
                  conflict_fields={day: month.conflicts for day, month in months.items() if month.conflicts},
                  levels=_details(levels), adjacent_changes=_details(changes), annual_2025=annual_private)
    output = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    s.require(OUTPUT.parent.resolve().is_relative_to((s.ROOT / "local").resolve()), "private output path")
    try:
        with OUTPUT.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(output)
    except FileExistsError:
        s.require(OUTPUT.is_file() and not OUTPUT.is_symlink() and
                  OUTPUT.read_text(encoding="utf-8") == output, "different existing private trade audit")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().archive), sort_keys=True, allow_nan=False))
