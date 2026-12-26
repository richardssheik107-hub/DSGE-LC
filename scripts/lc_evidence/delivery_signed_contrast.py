"""#515. Compare one signed opening tree at two continuation depths."""

from itertools import product
from pathlib import Path

import numpy as np


FILES = [Path(__file__).resolve()]
DEAD_ZONE = 1e-10
STATE_TOL = 1e-11
COLUMNS = ("spot", "output", "physical", "basis", "route_q", "route_c", "route_v")
LEVELS = ("spot", "forward", "q", "physical", "q_sc", "q_mica", "feed_sc", "feed_mica")


def _array(value, shape, detail):
    value = np.asarray(value)
    if value.shape != shape or value.dtype.kind not in "iuf" or not np.isfinite(value).all():
        raise ValueError(detail)
    return value


def _tree(states, controls, depth):
    if len(states) != depth + 1 or len(controls) != depth + 1:
        raise ValueError(f"Expected every saved layer at depth {depth}")
    x = [_array(value, (8**j, 27), f"Complete finite state layer {j}")
         for j, value in enumerate(states)]
    v = [_array(value, (8**j, 32), f"Complete finite control layer {j}")
         for j, value in enumerate(controls)]
    return x, v


def _levels(allocation, count):
    data = {name: _array(allocation[name], (count,), f"Finite branch outcome {name}").astype(float, copy=False)
            for name in LEVELS}
    if any(np.min(column) <= 0 for column in data.values()):
        raise ValueError("Log outcomes require positive levels")
    return data


def _log_ratio(numerator, denominator):
    """Use log1p near equality and separate logs for widely separated levels."""
    result = np.log(numerator) - np.log(denominator)
    delta = numerator - denominator
    close = abs(delta) <= denominator / 2.0
    result[close] = np.log1p(delta[close] / denominator[close])
    return result


def _outcomes(t, states, controls, layer):
    pair = []
    for j in range(layer + 2):
        allocation = t.allocation(states[j], controls[j])
        if j <= layer:
            expected = _array(t.move(states[j], allocation), (8**j, 8, 27), "Eight compressed successors")
            if not np.allclose(expected.reshape(-1, 27), states[j + 1], atol=STATE_TOL, rtol=0.0):
                raise ValueError("Stored states do not follow the original innovation order")
        if j >= layer:
            pair.append(_levels(allocation, 8**j))
    parent, child = pair
    lag = {name: np.repeat(value, 8) for name, value in parent.items()}

    def growth(name):
        return _log_ratio(child[name], lag[name])

    route_q = growth("q_sc") - growth("q_mica")
    route_c = growth("feed_sc") - growth("feed_mica")
    route_v = route_q - route_c
    load = []
    for route in ("sc", "mica"):
        output, capacity = "q_" + route, "feed_" + route
        load.append(_log_ratio(child[output] / child[capacity], lag[output] / lag[capacity]))
    if not np.allclose(route_v, load[0] - load[1], atol=1e-12, rtol=0.0):
        raise ArithmeticError("Relative load change must reconcile output and usable active capacity")
    return np.column_stack((growth("spot"), growth("q"), growth("physical"),
                            _log_ratio(child["forward"], child["spot"]), route_q, route_c, route_v))


def _statistics(left, right, delta):
    flat4, flat5 = abs(left) <= DEAD_ZONE, abs(right) <= DEAD_ZONE
    down = int(((left > DEAD_ZONE) & (right < -DEAD_ZONE)).sum())
    up = int(((left < -DEAD_ZONE) & (right > DEAD_ZONE)).sum())
    return dict(
        flips=down + up,
        positive_to_negative=down,
        negative_to_positive=up,
        max_abs_delta=float(abs(delta).max()),
        near_zero=dict(d4=int(flat4.sum()), d5=int(flat5.sum()), both=int((flat4 & flat5).sum()),
                       enters=int((~flat4 & flat5).sum()), leaves=int((flat4 & ~flat5).sum())),
    )


def compare(t, x4, v4, x5, v5, layer):
    """Compare two verified continuations from the same positive-collateral root.

    The caller establishes root-sign identity and verifies the original equations.
    This function checks complete array shapes and replays compressed transitions
    through the compared child. Paths are zero-based successor indices with the
    earliest index outermost. Concatenate these rows across the eight root signs
    in their original order to supply a full tree to #510.

    Vectors contain log changes in spot, output and physical stock, child
    log(F/P), and changes in the logs of the spodumene-to-mica ratios for output,
    usable enabled capacity and output per capacity. The dead zone is used only
    to classify directions on the supplied witnesses.
    """
    if not isinstance(layer, (int, np.integer)) or layer not in (0, 1):
        raise ValueError("Parent layer must be 0 or 1")
    a, u = _tree(x4, v4, 4)
    b, w = _tree(x5, v5, 5)
    if not np.allclose(a[0], b[0], atol=STATE_TOL, rtol=0.0):
        raise ValueError("Both continuation depths must share the inherited signed root")
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        d4 = _outcomes(t, a, u, layer)
        d5 = _outcomes(t, b, w, layer)
        delta = d5 - d4
    return dict(
        depths=[4, 5], layer=int(layer), paths=[list(path) for path in product(range(8), repeat=layer + 1)],
        dead_zone=DEAD_ZONE, dead_zone_scope="branch_direction_classification_only", global_error_bound=None,
        columns=list(COLUMNS), vectors=dict(d4=d4.tolist(), d5=d5.tolist(), delta=delta.tolist()),
        statistics={name: _statistics(d4[:, i], d5[:, i], delta[:, i]) for i, name in enumerate(COLUMNS)},
    )
