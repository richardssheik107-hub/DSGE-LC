"""#834 read-only monthly bands for two layers of the original #508 chart."""
from calendar import monthrange
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np

from . import delivery_capacity as old
from .record import ROOT, digest, fingerprints, mapped, months, read, require, rows


REG = ROOT / "references/lc_evidence_dispatch_industry_direct_20261229.json"
SOURCE_REG = ROOT / "references/lc_evidence_sc_denominator_20261225.json"
FILES = list(dict.fromkeys([REG, SOURCE_REG, old.OUT, *old.FILES, Path(__file__).resolve()]))
EDITIONS = {"A": "核验", "B": "试算02"}
ROUTES = ("sc", "mica")
WINDOWS = {"full25": "extension", "main21": "main"}


def _summary(bands):
    changes = [old.direction(old.ratio(current, prior))
               for prior, current in zip(bands, bands[1:])]
    return {
        "levels": len(bands),
        "fixed_relative_capacity": old.intersects(bands),
        "adjacent": {key: changes.count(key) for key in old.DIRECTIONS},
        "pairwise_disjoint": sum(not old.intersects(pair) for pair in combinations(bands, 2)),
        "leave_one_rejects_fixed": sum(
            not old.intersects(bands[:i] + bands[i + 1:]) for i in range(len(bands))
        ),
    }


def _bands(bars, certificate):
    width = old.axis_error(bars)
    rectangle, shared, bounds = {}, {}, {}
    for month, bar in bars.items():
        pairs = tuple(tuple(Fraction(bar[f"{route}_{endpoint}"]) for endpoint in ("low", "high"))
                      for route in ROUTES)
        center = tuple(Fraction(bar[route]) for route in ROUTES)
        require(all(0 < lo <= point <= hi for point, (lo, hi) in zip(center, pairs, strict=True)),
                "#834 positive ordered direct bands")
        bounds[month] = pairs
        rectangle[month] = old.ratio(*pairs)
        shared[month] = old.ratio(*tuple((value - width, value + width) for value in center))
        low, high = shared[month]
        require(rectangle[month][0] <= low <= high <= rectangle[month][1],
                "#834 common axis must tighten the direct rectangle")

    panels, summary = {}, {}
    for key, original in WINDOWS.items():
        dates = tuple(months(*certificate["windows"][original]))
        box = np.asarray([bounds[m] for m in dates], dtype=float)
        panels[key] = dict(month=dates, lo=box[:, :, 0], hi=box[:, :, 1],
                           days=np.asarray([monthrange(*map(int, m.split("-")))[1] for m in dates]))
        summary[key] = {}
        for method, all_month in (("shared_axis", shared), ("rectangle", rectangle)):
            stats = _summary([all_month[m] for m in dates])
            reference = certificate["result"][method][original]
            require(stats["fixed_relative_capacity"] == reference["fixed_relative_capacity"]
                    and stats["levels"] == reference["levels"]
                    and stats["adjacent"] == reference["directions"]["capacity"],
                    "#834 direct capacity checks must agree with #508")
            summary[key][method] = stats
    return panels, summary


def load(study, edition):
    """Return private direct chart rectangles and an edition-independent aggregate."""
    require(edition in EDITIONS and read(REG)["id"] == 834, "#834 registered A/B chart")
    certificate = old.verify(read(old.OUT))
    published = read(SOURCE_REG)["public_files"]["ZC20250710"]
    archive = Path(study) / "供给扩张_20261225/同源口径A"
    original = archive / "原件" / published["name"]
    require(original.stat().st_size == published["bytes"] and digest(original) == published["sha256"],
            "#834 original chart file differs")
    signature = read(old.STACK)["local_sha256"]["stack.csv"]
    bars = mapped(rows(archive / EDITIONS[edition] / "stack.csv", signature), "month")
    extent = months(*certificate["windows"]["extension"])
    require(extent == months(published["start"], published["end"])
            and list(bars) == extent and len(extent) == 25
            and certificate["windows"]["main"] == ["2023-10", "2025-06"],
            "#834 complete consecutive chart calendar")
    require(all((row["issue"], row["source_url"], row["sha256"]) ==
                (published["issue"], published["url"], published["sha256"]) for row in bars.values()),
            "#834 every capacity row must come from the one signed original")
    panels, count = _bands(bars, certificate)
    return panels, {
        "id": 834, "sha256_lf": fingerprints(FILES), "stack_sha256": signature,
        "source_sha256": published["sha256"], "source_issue": published["issue"],
        "panels": count,
    }
