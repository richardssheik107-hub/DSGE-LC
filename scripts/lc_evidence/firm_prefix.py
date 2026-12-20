"""R26 design only. Count sign histories before any evaluation or domain stop."""
import hashlib
import json

import numpy as np

from .record import require


def coverage(groups):
    """Key by initial stock multiplier and the complete sign history, including this date.

    The incremental columns depend on group order. Overlap with old_pressure and
    the final unions do not. Distinct keys need not imply independent observations.
    """
    pools = {}
    designs = []
    all_signs = set()
    for name, initial, tape in groups:
        a = np.asarray(tape)
        require(name not in pools and np.isfinite(initial), "Group or initial stock")
        require(a.ndim == 2 and a.size > 0 and a.dtype.kind in "iu" and
                a.min() >= 0 and a.max() < 16, "Invalid sign tape")
        paths = {row.tobytes() for row in a.astype(np.uint8, copy=False)}
        all_signs.update(paths)
        b = float(initial)
        full = {(b, p) for p in paths}
        prefixes = {(b, p[:i]) for p in paths for i in range(1, len(p) + 1)}
        pools[name] = (a.shape, full, prefixes)
        designs.append([name, b, a.tolist()])
    require(pools, "Empty design")

    complete, history = set(), set()
    results = {}
    for name, ((n, months), full, prefixes) in pools.items():
        r = dict(paths=n, months=months, requested=n * months,
                 distinct_paths=len(full), distinct_prefixes=len(prefixes),
                 added_paths=len(full - complete), added_prefixes=len(prefixes - history))
        if "old_pressure" in pools and name != "old_pressure":
            _, old, previous = pools["old_pressure"]
            r.update(old_pressure_paths=len(full & old), old_pressure_prefixes=len(prefixes & previous))
        results[name] = r
        complete.update(full)
        history.update(prefixes)

    summary = {k: sum(r[k] for r in results.values())
               for k in ("paths", "requested", "distinct_paths", "distinct_prefixes")}
    signature = hashlib.sha256(json.dumps(designs, separators=(",", ":")).encode()).hexdigest()
    return dict(scope="design_only", design_sha256=signature,
                note="Planned histories only. No realized coverage, independence or policy pass is implied.",
                group_sums=summary,
                union=dict(distinct_paths=len(complete), distinct_prefixes=len(history),
                           sign_sequences_ignoring_initial=len(all_signs)),
                groups=results)


def run():
    # Rebuild the old linear stress selection from public inputs, without policy files.
    from .firm_validation import tapes
    return coverage(tapes())


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
