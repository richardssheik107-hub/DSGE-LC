"""#621. Exact conditional outside-inventory bounds on separate calendar segments."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

from . import dispatch_gap as gap, dispatch_gap_release as released
from .record import ROOT, digest, fingerprints, read, require, write_json


DEST = ROOT / "local/dispatch_20261227/buffer"
FACTORS = (1, 4)
AREAS = {"strict": 14, "571_overlap": 12}
ZERO = Fraction(0)


def exact(band):
    result = tuple(Fraction(str(value)) for value in band)
    require(len(result) == 2 and result[0] <= result[1], "Ordered exact input band")
    return result


def split_calendar(months):
    ordered = sorted(months)
    require(len(ordered) == len(set(ordered)), "Repeated calendar month")
    groups = []
    for month in ordered:
        if not groups or gap.old.next_month(groups[-1][-1]) != month:
            groups.append([])
        groups[-1].append(month)
    return groups


def interval_certificate(inventory, flow):
    """Lower-bound capacity and opening stock using all ordered endpoint pairs."""
    opening, capacity = ZERO, ZERO
    binding = None
    for left, (stock_lower, stock_upper) in enumerate(inventory):
        low, high = ZERO, ZERO
        for right in range(left + 1, len(inventory)):
            a, b = flow[right - 1]
            low, high = low + a, high + b
            lower, upper = inventory[right]
            rise = stock_lower + low - upper
            fall = lower - high - stock_upper
            if left == 0:
                opening = max(opening, fall)
            for value, target in ((rise, right), (fall, left)):
                if value > capacity:
                    capacity = value
                    binding = {"left": left, "right": right, "outside_stock_endpoint": target}
    return opening, capacity, binding


def minimum_path(inventory, flow):
    """Use one shared plant stock at each endpoint; return exact primal and lower-bound certificates.

    Total stock W=I+J has increment in the net-flow band [a,b]. Each observed
    plant lower bound propagates forward with a and backward with b. Their
    upper envelope is the pointwise smallest feasible W and still has
    increments in [a,b]. Choosing I=min(W, upper) minimizes J at each endpoint.
    """
    require(len(inventory) == len(flow) + 1 and bool(flow), "A segment needs both stock endpoints")
    inv = [exact(band) for band in inventory]
    net = [exact(band) for band in flow]
    require(all(lower >= 0 for lower, _ in inv), "Nonnegative plant-inventory bands")
    past = [inv[0][0]]
    for band, (lo, _) in zip(inv[1:], net, strict=True):
        past.append(max(band[0], past[-1] + lo))
    future = [inv[-1][0]]
    for band, (_, hi) in zip(reversed(inv[:-1]), reversed(net), strict=True):
        future.append(max(band[0], future[-1] - hi))
    total = [max(a, b) for a, b in zip(past, reversed(future), strict=True)]
    plant = [min(value, upper) for value, (_, upper) in zip(total, inv, strict=True)]
    outside = [value - held for value, held in zip(total, plant, strict=True)]
    realized = [b - a for a, b in zip(total, total[1:])]
    opening, capacity, binding = interval_certificate(inv, net)
    require(outside[0] == opening and max(outside) == capacity, "Primal matches both lower bounds")
    require(all(lower <= held <= upper for held, (lower, upper) in zip(plant, inv, strict=True))
            and all(ZERO <= amount <= capacity for amount in outside), "Feasible stock endpoints")
    require(all(lower <= value <= upper for value, (lower, upper) in zip(realized, net, strict=True)),
            "Feasible monthly flow bands")
    return dict(opening=opening, capacity=capacity, binding=binding, plant=plant,
                outside=outside, total=total, flow=realized)


def segment(months, measurements, uses, imports, factor):
    first = measurements[months[0]]["i0"]
    inventory = [exact(gap.old.band(first, factor))]
    flow = []
    for month in months:
        row = measurements[month]
        require(row["i0"] == first, "Adjacent rows disagree on the shared plant stock endpoint")
        first = row["i"]
        inventory.append(exact(gap.old.band(first, factor)))
        q = exact(gap.old.band(row["q"], factor))
        u = uses[month]
        consumed = exact(gap.old.band((gap.D(str(u["value"])), gap.D(str(u["half"]))), factor))
        trade = exact(gap.bounds(imports[month], factor, "outer"))
        flow.append((q[0] + trade[0] - consumed[1], q[1] + trade[1] - consumed[0]))
    path = minimum_path(inventory, flow)
    return {
        "months": months,
        "endpoints": [gap.old.previous(months[0]), *months],
        "trade_conflict_months_kept_in_envelope": sum(imports[d]["conflict"] for d in months),
        "plant_bands_t": [[str(value) for value in band] for band in inventory],
        "net_flow_bands_t": [[str(value) for value in band] for band in flow],
        "minimum_opening_outside_t": str(path["opening"]),
        "minimum_capacity_t": str(path["capacity"]),
        "binding_endpoint_pair": path["binding"],
        "witness": {
            "plant_t": list(map(str, path["plant"])),
            "minimum_outside_by_endpoint_t": list(map(str, path["outside"])),
            "total_t": list(map(str, path["total"])),
            "net_flow_t": list(map(str, path["flow"])),
        },
    }


def calculate(measurements, uses, imports, receipt):
    results = {}
    for factor in FACTORS:
        classified = gap.comparison(measurements, uses, imports, factor, "outer")
        strict = {month: row for month, row in classified.items() if row["strict"]}
        areas = {"strict": strict, "571_overlap": {month: row for month, row in strict.items() if row["original"]}}
        results[str(factor)] = {}
        registered = receipt["results"][f"outer{factor}"]
        for name, labelled in areas.items():
            expect = registered["market"] if name == "571_overlap" else registered
            signs = gap.signs(row["remaining"] for row in labelled.values())
            require(len(labelled) == AREAS[name] and [signs[key] for key in receipt["order"]] == expect["remaining"],
                    "The reconstructed cohort differs from the signed #615 counts")
            pieces = [segment(group, measurements, uses, imports, factor) for group in split_calendar(labelled)]
            results[str(factor)][name] = {"months": len(labelled), "segments": pieces}
    for name in AREAS:
        small = results["1"][name]["segments"]
        wide = results["4"][name]["segments"]
        for a, b in zip(small, wide, strict=True):
            require(a["months"] == b["months"] and all(Fraction(b[key]) <= Fraction(a[key])
                    for key in ("minimum_opening_outside_t", "minimum_capacity_t")),
                    "Widening bands cannot increase a lower bound or change support")
    return results


def brief(results):
    return {
        factor: {
            name: {
                "months": scope["months"],
                "segments": len(scope["segments"]),
                "positive_opening_bound": sum(Fraction(s["minimum_opening_outside_t"]) > ZERO
                                              for s in scope["segments"]),
                "positive_capacity_bound": sum(Fraction(s["minimum_capacity_t"]) > ZERO
                                               for s in scope["segments"]),
                "exact_certificates": len(scope["segments"]),
            }
            for name, scope in areas.items()
        }
        for factor, areas in results.items()
    }


def run(study, archive, dest=DEST):
    output = dest.resolve()
    for source in (study, archive):
        require(not source.resolve().is_relative_to(ROOT), "Use authorized private source paths")
    require(output.is_relative_to(DEST.resolve()) or not output.is_relative_to(ROOT),
            "Use the ignored buffer directory or a separate private directory")
    receipt = read(released.PUBLIC)
    released.verify(receipt)
    measurements = gap.material(study, "A")
    require(measurements == gap.material(study, "B"), "Signed factory editions disagree")
    used = released.use.use(archive)
    trade = released.trade.net(archive)
    results = calculate(measurements, used, trade, receipt)
    summary = brief(results)
    report = {
        "id": 621,
        "base_615_receipt_sha256": digest(released.PUBLIC),
        "sha256_lf": fingerprints([Path(__file__).resolve()]),
        "assumptions": {
            "equation": "Outside stock change equals production plus net imports minus reported use minus plant stock change.",
            "scope": "One common physical survey boundary, no residual measurement errors beyond the displayed bands, and zero additional outside losses.",
            "bands": "Use the outer net-import band from #615 at one and four times native display half-widths. Allow any trade value in that band and retain the conflict month.",
            "joint_endpoint": "One plant observation and one stock per endpoint. Disconnect all missing calendar months and impose no stock carry across segments.",
            "bounds": "Independently conditional on each segment. Exact in the stated display-band relaxation; conservative with respect to the narrower underlying trade-source possibilities.",
            "evidence": "These are conditional requirements, not estimates of actual outside stock, capacity, or ownership.",
        },
        "summary": summary,
        "segments_private_t": results,
    }
    target = output / "audit.json"
    if target.exists():
        require(read(target) == report, "Existing private buffer replay differs")
    else:
        write_json(target, report)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--dest", type=Path, default=DEST)
    options = parser.parse_args()
    print(json.dumps(run(options.study, options.archive, options.dest), sort_keys=True))


if __name__ == "__main__":
    main()
