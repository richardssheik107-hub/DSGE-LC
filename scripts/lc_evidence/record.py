"""Read hashed input catalogues and keep licensed rows out of portable checks."""

import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VERIFY = ROOT / "docs/validation"
VINTAGE = "20261216"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(path, lf=False):
    data = Path(path).read_bytes()
    if lf:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def doc(key):
    return VERIFY / f"lc_phase1_{key}_{VINTAGE}.json"


def audit(key):
    return VERIFY / f"lc_evidence_{key}_{VINTAGE}.json"


def rows(path, expected=None):
    if expected is not None:
        require(digest(path) == expected, f"Input digest mismatch for {Path(path).name}")
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def mapped(table, key):
    data = {r[key]: r for r in table}
    require(len(data) == len(table), f"Duplicate {key}")
    return data


def months(start, end):
    def n(m):
        y, t = map(int, m.split("-"))
        require(1 <= t <= 12, "Calendar month")
        return y * 12 + t - 1

    return [f"{i // 12:04}-{i % 12 + 1:02}" for i in range(n(start), n(end) + 1)]


def measurement(home, file, section="经营成本核对"):
    known = read(doc("measurement"))["local_output_sha256"][section][file]
    return rows(home / section / file, known)


def intake(home, file):
    known = read(doc("intake"))["files"][file]
    result = rows(home / "补采_联合核查/数据表" / file, known["sha256"])
    require(len(result) == known["rows"], "Intake rows")
    return result


def write_csv(path, series):
    series = list(series)
    require(len(series), "Empty table")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(series[0]), lineterminator="\n")
        w.writeheader()
        for row in series:
            require(row.keys() == series[0].keys(), f"Missing column in {path.name}")
            w.writerow(row)


def write_json(path, info):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(info, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def fingerprints(files):
    return {p.relative_to(ROOT).as_posix(): digest(p, True) for p in [HERE / "record.py", *files]}


def check_hashes(record, files):
    require(record["sha256_lf"] == fingerprints(files), "Portable check failed. Source or input changed.")


def private_directory(out):
    p = out.resolve()
    require(
        not p.is_relative_to(ROOT) or p.is_relative_to(ROOT / "local"),
        "Use ignored local/ for private data",
    )
    require(not p.exists() or not any(p.iterdir()), "Use a fresh output directory")
    p.mkdir(exist_ok=True, parents=True)
    return p


def finish(directory, record, tables):
    for name, table in tables.items():
        write_csv(directory / name, table)
    record["local_sha256"] = {k: digest(directory / k) for k in tables}
    write_json(directory / "audit.json", record)
    return record


def close(a, b, tol=1e-8):
    require(
        math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, abs_tol=tol, rel_tol=1e-11),
        "Identity failed",
    )
